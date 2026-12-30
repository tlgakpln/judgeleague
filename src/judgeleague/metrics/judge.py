"""Ask a judge model for a verdict: prompt files, delimited data, one repair, call tracking."""

import copy
import hashlib
import inspect
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.resources import files
from string import Template
from typing import TYPE_CHECKING, cast

from judgeleague.core.types import Completion, Message, MetricResult, Sample, TestCase
from judgeleague.metrics.base import _SECRET, BaseMetric, invalid
from judgeleague.metrics.json_schema import _unique_keys
from judgeleague.metrics.judge_input import Block, JudgeError, is_video, render_blocks

if TYPE_CHECKING:  # providers load httpx, so they are imported only when used
    from judgeleague.providers.base import Provider

_Check = Callable[[dict], dict]  # returns the verdict, or raises ValueError naming the problem
_REASON_LIMIT = 500
_CALLS: ContextVar[tuple[list[Completion], ...]] = ContextVar("judgeleague_judge_calls", default=())


@contextmanager
def track_judge_calls() -> Iterator[list[Completion]]:
    """Collect every judge completion made inside the block, repair calls included.

    Blocks may nest, tasks started inside a block report to it, and concurrent tasks that
    each open their own block do not mix.
    """
    calls: list[Completion] = []
    token = _CALLS.set((*_CALLS.get(), calls))
    try:
        yield calls
    finally:
        _CALLS.reset(token)


def load_prompt(name: str, lang: str = "en") -> dict:
    """Read the shared judge prompt and a metric's own, plus a sha256 of their text."""
    import yaml

    root = files("judgeleague.metrics") / "prompts"
    languages = sorted(path.name for path in root.iterdir() if path.is_dir())
    if lang not in languages:
        raise ValueError(f"unknown prompt language {lang!r}; available: {', '.join(languages)}")
    texts = [(root / lang / f"{file}.yaml").read_text("utf-8") for file in ("judge", name)]
    shared, own = (yaml.safe_load(text) for text in texts)
    digest = hashlib.sha256("\0".join(texts).encode("utf-8")).hexdigest()
    return {**shared, **own, "sha256": digest}


def _parse(text: str, check: _Check) -> dict:
    # From the first brace to the last: a fence or prose around the object is fine, but of
    # two objects (say, one quoted from the data) neither is picked.
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("there is no JSON object in the reply")
    try:
        data = json.loads(text[start : end + 1], strict=False, object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError) as error:
        raise ValueError(f"the reply is not one valid JSON object: {error}") from error
    return check(data)


async def ask_judge(
    provider: "Provider",
    messages: Sequence[Message],
    check: _Check,
    repair: str,
    *,
    repeat: int = 0,
    params: Mapping[str, object] | None = None,
) -> dict:
    """Ask for a JSON verdict, with exactly one repair call if the reply cannot be used.

    repair is the follow-up message; $problem in it becomes what was wrong. Raises
    JudgeError when there is still no verdict or the judge stopped early.
    """
    messages = list(messages)
    for repaired in (False, True):
        completion = await provider.complete(messages, repeat=repeat, **(params or {}))
        for calls in _CALLS.get():
            calls.append(completion)
        if completion.stop_reason != "stop":
            raise JudgeError(
                f"the judge did not finish its reply (stop_reason: {completion.stop_reason})"
            )
        try:
            return _parse(completion.text, check)
        except ValueError as error:
            if repaired:
                raise JudgeError(f"unusable judge reply after one repair: {error}") from error
            # The reply and the complaint make this request differ from every first request.
            messages += [
                Message(role="assistant", content=completion.text.strip() or "(empty reply)"),
                Message(role="user", content=Template(repair).substitute(problem=error).strip()),
            ]
    raise AssertionError("unreachable: the second attempt returns or raises")


def _reasoned(data: dict, key: str, value: object) -> dict:
    reasoning = data.get("reasoning")
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise ValueError('"reasoning" must be a non-empty string')
    return {"reasoning": reasoning.strip(), key: value}


def _check_binary(data: dict) -> dict:
    verdict = data.get("verdict")
    verdict = verdict.strip().lower() if isinstance(verdict, str) else None
    if verdict not in ("pass", "fail"):
        raise ValueError('"verdict" must be "pass" or "fail"')
    return _reasoned(data, "verdict", verdict)


def _check_scale(data: dict) -> dict:
    score = data.get("score")
    if type(score) not in (int, float) or score not in (1, 2, 3, 4, 5):
        raise ValueError('"score" must be a whole number from 1 to 5')
    return _reasoned(data, "score", int(score))


SCALES = {"binary": _check_binary, "1-5": _check_scale}


class JudgeMetric(BaseMetric):
    """Base class of judge metrics; subclasses set prompt_file and implement _grade().

    provider is a provider object or "kind:model" text, built at first use. judge_params go
    to every judge call; no sampling parameter is sent unless given there.
    """

    prompt_file: str
    needs_expected = False  # if True, a case without an expected value costs no call

    def __new__(cls, *args: object, **kwargs: object):
        """Record the provider for describe() as its "kind:model" text, not as an object."""
        try:
            bound = inspect.signature(cls.__init__).bind(None, *args, **kwargs)
        except TypeError:  # __init__ is about to report it
            return super().__new__(cls, *args, **kwargs)
        if "provider" in bound.arguments:
            provider = bound.arguments["provider"]
            bound.arguments["provider"] = getattr(provider, "id", provider)
        return super().__new__(cls, *bound.args[1:], **bound.kwargs)

    def __init__(
        self,
        provider: "Provider | str",
        name: str | None = None,
        lang: str = "en",
        judge_params: dict | None = None,
        prompt_version: str | None = None,
        prompt_sha256: str | None = None,
    ) -> None:
        super().__init__(name)
        if isinstance(provider, str):
            _check_spec(provider)
            self.judge_id, self._provider = provider, None
        elif hasattr(provider, "complete") and isinstance(getattr(provider, "id", None), str):
            self.judge_id, self._provider = provider.id, provider
        else:
            raise ValueError('provider must be a provider object or "kind:model" text')
        self._owns_provider = isinstance(provider, str)
        params = dict(judge_params or {})
        refused = sorted(
            key for key in params if key in ("messages", "model", "repeat") or _SECRET.search(key)
        )
        if refused:
            raise ValueError(f"judge_params cannot set {', '.join(refused)}")
        self.judge_params = copy.deepcopy(params)
        self.lang = lang
        self._prompt = load_prompt(self.prompt_file, lang)
        self.prompt_version = str(self._prompt["version"])
        self.prompt_sha256 = self._prompt["sha256"]
        # A description made with another prompt must not silently build a different judge.
        for label, wanted, found in (
            ("prompt_version", prompt_version, self.prompt_version),
            ("prompt_sha256", prompt_sha256, self.prompt_sha256),
        ):
            if wanted is not None and wanted != found:
                raise ValueError(f"the prompt changed: {label} is {found}, not {wanted}")

    @property
    def provider(self) -> "Provider":
        """The judge; built now if it was given as text, which raises if its key is missing."""
        if self._provider is None:
            from judgeleague.providers.factory import create_provider

            self._provider = create_provider(cast(str, self.judge_id))
        return self._provider

    async def aclose(self) -> None:
        """Close the provider if this metric built it."""
        if self._owns_provider and self._provider is not None:
            await self._provider.aclose()

    def describe(self) -> dict[str, object]:
        """Kind, options, judge id and prompt identity; connection settings are left out."""
        prompt = {"prompt_version": self.prompt_version, "prompt_sha256": self.prompt_sha256}
        return {**super().describe(), **prompt}

    async def _judge(
        self, task: str, reply: str, blocks: Sequence[Block], check: _Check, repeat: int
    ) -> dict:
        """Send the task and the data; reply names the reply format in judge.yaml."""
        prompt = self._prompt
        if "frames" in prompt and is_video(v for _, v in blocks if not isinstance(v, str)):
            task = f"{task.strip()}\n\n{prompt['frames'].strip()}"
        code, content = render_blocks(blocks, prompt["reminder"])
        system = Template(prompt["system"]).substitute(
            code=code, task=task.strip(), format=prompt["format"][reply].strip()
        )
        messages = [
            Message(role="system", content=system.strip()),
            Message(role="user", content=content),
        ]
        return await ask_judge(
            self.provider,
            messages,
            check,
            prompt["repair"],
            repeat=repeat,
            params=self.judge_params,
        )

    async def _rate(
        self, task: str, scale: str, blocks: Sequence[Block], repeat: int
    ) -> MetricResult:
        """Ask for pass/fail ("binary") or a "1-5" score and turn the reply into a result."""
        data = await self._judge(task, scale, blocks, SCALES[scale], repeat)
        reason = data["reasoning"][:_REASON_LIMIT]
        if scale == "binary":
            return MetricResult(value=int(data["verdict"] == "pass"), reason=reason)
        score = data["score"]
        return MetricResult(value=(score - 1) / 4, raw=score, unit="1-5", reason=reason)

    def blocker(self, case: TestCase) -> str | None:
        """Why no answer to this case can be judged, so that no call is made; None if it can."""
        missing = self.needs_expected and case.expected is None
        return "the test case has no expected value" if missing else None

    async def _evaluate(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        if reason := self.blocker(case):
            return invalid(reason)
        try:
            return await self._grade(case, sample, repeat)
        except JudgeError as error:
            return invalid(str(error))

    async def _grade(self, case: TestCase, sample: Sample, repeat: int) -> MetricResult:
        raise NotImplementedError


def _check_spec(spec: str) -> None:
    """Fail on a mistyped provider now, not once per sample; nothing is read or sent."""
    from judgeleague.providers.factory import create_provider

    try:
        create_provider(spec, api_key="unused", key_required=False)
    except ValueError as error:
        raise ValueError(f"{error} (a custom provider must be passed as an object)") from error

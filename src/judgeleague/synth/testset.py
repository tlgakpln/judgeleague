"""generate_testset(): questions with answers and supporting quotes, written by a model."""

import hashlib
import re
import warnings
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from importlib.resources import files
from pathlib import Path
from string import Template
from typing import TYPE_CHECKING, TypeVar, cast

from judgeleague.core.dataset import _content_id
from judgeleague.core.types import Message, Sample, TestCase
from judgeleague.execution import run_sync
from judgeleague.metrics.judge import ask_judge, track_judge_calls
from judgeleague.metrics.judge_input import JudgeError, render_blocks
from judgeleague.metrics.reference import _fold
from judgeleague.metrics.rubric import Correctness
from judgeleague.synth.documents import draw

if TYPE_CHECKING:
    from judgeleague.providers.base import Provider

T = TypeVar("T")
DUPLICATE_OVERLAP = 0.8  # shared words / all words of two questions (Jaccard)
# Wording that only makes sense with the document at hand, in English.
_NEEDS_DOCUMENT = re.compile(
    r"\b(?:this|the (?:given|above|following|provided)) "
    r"(?:text|passage|document|excerpt|section|paragraph|article|context)\b"
    r"|\b(?:in|from|according to|based on) the (?:text|passage|excerpt|section|paragraph|context)\b"
    r"|\b(?:mentioned|described|listed|shown|stated) (?:above|below|earlier)\b"
    r"|\b(?:text|passage|section|table|list) (?:above|below)\b|\babove-mentioned\b",
    re.IGNORECASE,
)


def load_synth_prompt(lang: str, name: str = "generate") -> dict:
    """The prompts of a file in a language and a sha256 of that file."""
    import yaml

    root = files("judgeleague.synth") / "prompts"
    languages = sorted(path.name for path in root.iterdir() if path.is_dir())
    if lang not in languages:
        raise ValueError(f"unknown prompt language {lang!r}; available: {', '.join(languages)}")
    text = (root / lang / f"{name}.yaml").read_text("utf-8")
    return {**yaml.safe_load(text), "sha256": hashlib.sha256(text.encode()).hexdigest()}


def _strings(*keys: str):
    def check(data: dict) -> dict:
        if wrong := [key for key in keys if not isinstance(data.get(key), str)]:
            raise ValueError(f"{', '.join(map(repr, wrong))} must be a string")
        return {key: data[key].strip() for key in keys}

    return check


async def _ask(
    provider, prompt: dict, task: str, blocks: list, check: Callable, **values: object
) -> dict:
    code, content = render_blocks(blocks, prompt["reminder"])
    system = Template(prompt[task]).substitute(values, code=code).strip()
    messages = [Message(role="system", content=system), Message(role="user", content=content)]
    return await ask_judge(provider, messages, check, prompt["repair"])


def _check_limit(provider, max_cost_usd: float | None) -> None:
    """Refuse a cost limit that could not be kept, before any call."""
    if max_cost_usd is None:
        return
    if max_cost_usd <= 0:
        raise ValueError("max_cost_usd must be above 0")
    if getattr(provider, "_price", ()) is None:
        raise ValueError(
            f"max_cost_usd needs a price for {provider.id}; set price to [input, output] "
            "in USD per million tokens, or [0, 0] for a local model"
        )


def _with_provider(provider: "Provider | str", work: Callable[["Provider"], Awaitable[T]]) -> T:
    """Run work with a provider; one made here from "kind:model" text is closed again."""
    built = isinstance(provider, str)
    if built:
        from judgeleague.providers.factory import create_provider

        provider = create_provider(cast(str, provider))
    model = cast("Provider", provider)  # text has been turned into one above

    async def run():
        try:
            return await work(model)
        finally:
            if built:
                await model.aclose()

    return run_sync(run)


def _words(question: str) -> set[str]:
    return set(re.findall(r"\w+", _fold(question)))


def _fault(found: dict, passage: str, seen: list[set[str]]) -> str | None:
    """Why code alone rejects a generated pair; None if it passes."""
    question, quote = found["question"], " ".join(found["quote"].split())
    if not question:
        return "no question"
    if not found["answer"]:
        return "empty answer"
    if not quote or quote not in " ".join(passage.split()):
        return "quote not in the text"
    if _NEEDS_DOCUMENT.search(question):
        return "question needs the document"
    words = _words(question)
    if any(len(words & old) >= DUPLICATE_OVERLAP * len(words | old) for old in seen):
        return "duplicate question"
    return None


async def generate(
    drawn: Sequence[tuple[str, str]],
    provider: "Provider",
    *,
    lang: str = "en",
    verify: bool = True,
    max_cost_usd: float | None = None,
) -> tuple[list[TestCase], Counter, float | None]:
    """(cases, dropped by reason, cost at which it stopped early or None) for drawn passages."""
    prompt = load_synth_prompt(lang)
    judge = Correctness(provider, lang=lang) if verify else None
    _check_limit(provider, max_cost_usd)
    cases: list[TestCase] = []
    dropped: Counter = Counter()
    seen: list[set[str]] = []
    with track_judge_calls() as calls:
        for name, passage in drawn:
            spent = sum(call.cost_usd or 0 for call in calls)
            if max_cost_usd is not None and spent >= max_cost_usd:
                return cases, dropped, spent
            blocks = [("passage", passage)]
            try:
                check = _strings("question", "answer", "quote")
                found = await _ask(provider, prompt, "write", blocks, check)
            except JudgeError:
                dropped["unusable reply"] += 1
                continue
            if fault := _fault(found, passage, seen):
                dropped[fault] += 1
                continue
            case = TestCase(
                id="pending",
                input=found["question"],
                expected=found["answer"],
                contexts=[passage],
                group=name,
                metadata={
                    "source": name,
                    "quote": found["quote"],
                    "synthetic": True,
                    "model": provider.id,
                    "prompt_version": str(prompt["version"]),
                },
            )
            case = case.model_copy(update={"id": _content_id(case)})
            if judge:
                try:
                    question = [*blocks, ("question", found["question"])]
                    second = await _ask(provider, prompt, "answer", question, _strings("answer"))
                except JudgeError:
                    dropped["could not be verified"] += 1
                    continue
                sample = Sample(test_case_id=case.id, output=second["answer"])
                verdict = await judge.score(case, sample)
                if verdict.value != 1:
                    reason = "could not be verified" if verdict.value is None else None
                    dropped[reason or "second answer disagrees"] += 1
                    continue
            seen.append(_words(found["question"]))
            cases.append(case)
    return cases, dropped, None


def summary(cases: int, wanted: int, dropped: Counter, stopped: float | None) -> str | None:
    """One line on what is missing from a set; None if all wanted cases are there."""
    if cases >= wanted and not dropped:
        return None
    text = f"made {cases} of {wanted} test cases"
    if dropped:
        text += "; dropped: " + ", ".join(f"{n} {why}" for why, n in sorted(dropped.items()))
    if stopped is not None:
        text += f"; stopped at the cost limit after ${stopped:.4f}"
    return text


def generate_testset(
    documents: Sequence[str | Path],
    provider: "Provider | str",
    *,
    n: int = 20,
    lang: str = "en",
    seed: int = 0,
    chunk_size: int = 1500,
    verify: bool = True,
    max_cost_usd: float | None = None,
) -> list[TestCase]:
    """Test cases a model writes from .txt/.md files or texts; fewer than n come with a warning.

    One question per passage, at most n passages. Code drops pairs whose quote is not in the
    passage, that need the document or repeat a question; verify=True also has the question
    answered again and compared. Synthetic questions are easier than real ones: read them.
    The documents are sent to the provider.
    """
    drawn = draw(documents, n, seed=seed, chunk_size=chunk_size)
    cases, dropped, stopped = _with_provider(
        provider,
        lambda model: generate(drawn, model, lang=lang, verify=verify, max_cost_usd=max_cost_usd),
    )
    if text := summary(len(cases), n, dropped, stopped):
        warnings.warn(text, stacklevel=2)
    return cases

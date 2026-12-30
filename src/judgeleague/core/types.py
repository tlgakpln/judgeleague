"""All pydantic data models shared across judgeleague."""

import hashlib
import mimetypes
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, Self, cast

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_serializer,
    model_validator,
)

from judgeleague.core.report_types import TrustReport as TrustReport
from judgeleague.core.report_types import Verdict as Verdict

AttachmentKind = Literal["image", "audio", "video", "document", "data"]
StopReason = Literal["stop", "length", "refusal", "other"]
_Count = Annotated[int, Field(ge=0)]
_Amount = Annotated[float, Field(ge=0)]
if TYPE_CHECKING:  # free-form JSON that code reads by key; pydantic still checks it is JSON
    _Lock = dict[str, Any]
else:
    _Lock = dict[str, JsonValue]
_SURROGATE = re.compile(r"[\ud800-\udfff]")


def _clean(value: object) -> object:
    """Replace lone surrogates, which cannot be stored as UTF-8, at any depth."""
    if isinstance(value, str):
        return _SURROGATE.sub("\ufffd", value)
    if isinstance(value, dict):
        return {_clean(key): _clean(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return list(map(_clean, value))
    if isinstance(value, BaseModel):
        return value.model_copy(update={k: _clean(v) for k, v in value.__dict__.items()})
    return value


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class _StoredModel(_Model):
    @model_validator(mode="before")
    @classmethod
    def _clean_text(cls, data: object) -> object:
        return _clean(data) if isinstance(data, dict) else data


class Attachment(_Model):
    """A file carried along with a test case, sample or message."""

    kind: AttachmentKind
    uri: str
    mime: str
    sha256: str | None = None
    at: float | None = Field(default=None, ge=0)  # seconds into the video this frame is from

    @model_validator(mode="after")
    def _only_frames_have_a_time(self) -> Self:
        if self.at is not None and self.kind != "image":
            raise ValueError("only an image, a frame of a video, can have a time (at)")
        return self

    @model_serializer(mode="wrap")
    def _leave_out_no_time(self, dump: Callable) -> dict:
        # Case ids, dataset hashes and cached judge replies from before "at" existed stay valid.
        data = dump(self)
        if data.get("at", 0) is None:
            del data["at"]
        return data

    @property
    def is_remote(self) -> bool:
        """True for an http(s) URL; any other uri is a local path."""
        return self.uri.lower().startswith(("http://", "https://"))

    @classmethod
    def from_path(cls, path: str | Path, kind: AttachmentKind | None = None) -> Self:
        """Describe a local file; the kind is inferred from the mime type unless given."""
        path = Path(path)
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if kind is None:
            major = mime.split("/")[0]
            known = major if major in ("image", "audio", "video") else "document"
            kind = cast(AttachmentKind, known)
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        return cls(kind=kind, uri=path.as_posix(), mime=mime, sha256=digest)


class TextPart(_Model):
    """Text piece of a multimodal message."""

    type: Literal["text"] = "text"
    text: str


class _MediaPart(_Model):
    attachment: Attachment
    if TYPE_CHECKING:  # each subclass declares its own Literal field
        type: str

    @model_validator(mode="after")
    def _match_kind(self) -> Self:
        if self.attachment.kind != self.type:
            raise ValueError(f"{self.type} part needs an attachment of kind {self.type!r}")
        return self


class ImagePart(_MediaPart):
    """Image piece of a multimodal message."""

    type: Literal["image"] = "image"


class AudioPart(_MediaPart):
    """Audio piece of a multimodal message."""

    type: Literal["audio"] = "audio"


Part = Annotated[TextPart | ImagePart | AudioPart, Field(discriminator="type")]


class Message(_Model):
    """One chat message sent to a provider."""

    role: Literal["system", "user", "assistant"]
    content: str | list[Part]


class ToolCall(_Model):
    """A tool invocation made by the app."""

    name: str
    arguments: dict[str, JsonValue] = {}
    result: JsonValue = None


class Step(_Model):
    """One thing the app did or saw while answering."""

    kind: Literal["message", "tool", "action", "observation", "state"]
    name: str | None = None
    content: JsonValue = None  # for tool steps: {"arguments": {...}, "result": ...}
    t_ms: _Amount | None = None
    attachments: list[Attachment] = []

    @model_validator(mode="after")
    def _check_tool(self) -> Self:
        if self.kind == "tool":
            if not self.name:
                raise ValueError("a tool step needs a name")
            keys = set(self.content) if isinstance(self.content, dict) else None
            if keys is None or not keys <= {"arguments", "result"}:
                raise ValueError("tool step content must be {'arguments': ..., 'result': ...}")
            arguments = cast(dict, self.content)  # checked above
            self.content = ToolCall(name=self.name, **arguments).model_dump(exclude={"name"})
        return self

    @classmethod
    def from_tool_call(cls, call: ToolCall, t_ms: float | None = None) -> Self:
        """Record a tool call as a step."""
        return cls(
            kind="tool", name=call.name, content=call.model_dump(exclude={"name"}), t_ms=t_ms
        )


class TestCase(_StoredModel):
    """One dataset entry to run the app on."""

    __test__: ClassVar[bool] = False  # keeps pytest from collecting this class

    id: str = Field(min_length=1)
    input: str | Annotated[list[Message], Field(min_length=1)]
    attachments: list[Attachment] = []
    expected: str | Annotated[list[str], Field(min_length=1)] | None = None  # list: any one
    expected_tools: list[ToolCall] | None = None
    contexts: list[str] | None = None
    group: str | None = None  # cases sharing a source; statistics cluster by it
    metadata: dict[str, JsonValue] = {}


class Sample(_StoredModel):
    """One execution of the app on a test case."""

    id: str = ""  # defaults to "{test_case_id}:{run_idx}"
    test_case_id: str
    run_idx: _Count = 0
    output: str = ""
    attachments: list[Attachment] = []
    retrieved_contexts: list[str] | None = None
    steps: list[Step] | None = None  # None: not recorded; []: nothing happened
    metadata: dict[str, JsonValue] = {}
    latency_ms: _Amount | None = None
    cost_usd: _Amount | None = None
    error: str | None = None

    @property
    def tool_calls(self) -> list[ToolCall] | None:
        """The tool steps as calls; None if steps were not recorded."""
        tools = None if self.steps is None else [s for s in self.steps if s.kind == "tool"]
        if tools is None:
            return None
        # _check_tool has made sure a tool step has a name and a mapping as content.
        return [ToolCall(name=cast(str, s.name), **cast(dict, s.content)) for s in tools]

    @model_validator(mode="after")
    def _default_id(self) -> Self:
        if not self.id:
            self.id = f"{self.test_case_id}:{self.run_idx}"
        return self


class MetricResult(_StoredModel):
    """Outcome of one metric; an invalid result carries no value."""

    model_config = ConfigDict(frozen=True)

    value: Annotated[float, Field(ge=0, le=1)] | None = None
    status: Literal["ok", "invalid"] = "ok"
    reason: str | None = None
    raw: float | None = None  # the measurement behind value, e.g. a distance
    unit: str | None = None

    @model_validator(mode="after")
    def _value_matches_status(self) -> Self:
        if (self.status == "ok") != (self.value is not None):
            raise ValueError("status 'ok' requires a value and 'invalid' requires none")
        if self.unit is not None and self.raw is None:
            raise ValueError("a unit needs a raw value")
        return self


class Score(MetricResult):
    """A metric result attached to a sample."""

    sample_id: str
    metric: str
    judge_id: str | None = None
    repeat: _Count = 0


class Completion(_Model):
    """A provider's answer to one request."""

    text: str
    model: str
    fingerprint: str | None = None
    stop_reason: StopReason
    input_tokens: _Count | None = None  # None when the server did not report usage
    output_tokens: _Count | None = None
    cost_usd: _Amount | None = None  # 0 when cached; None without a price or token counts
    cached: bool = False  # not paid for by this call: from disk, or shared with another caller
    latency_ms: _Amount


class Run(_Model):
    """One evaluation run with its samples and scores."""

    id: str = Field(min_length=1)
    created_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    name: str | None = None
    config_hash: str
    lock: _Lock = {}
    cases: list[TestCase] = []  # may be empty for imported results
    samples: list[Sample] = []
    scores: list[Score] = []
    complete: bool = True  # False while an evaluation is running or after it stopped early
    drift_warnings: list[str] | None = None  # None: not compared with eval.lock
    # What judging cost, apart from the app's own cost in the samples. None: unknown.
    judge_calls: _Count | None = None
    judge_input_tokens: _Count | None = None
    judge_output_tokens: _Count | None = None
    judge_cost_usd: _Amount | None = None

    @field_validator("created_at")
    @classmethod
    def _to_utc(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _check_references(self) -> Self:
        ids = {sample.id for sample in self.samples}
        if len(ids) != len(self.samples):
            raise ValueError("sample ids must be unique within a run")
        unknown = sorted({score.sample_id for score in self.scores} - ids)
        if unknown:
            raise ValueError(f"scores reference unknown sample ids: {unknown}")
        keys = {(score.sample_id, score.metric, score.repeat) for score in self.scores}
        if len(keys) != len(self.scores):
            raise ValueError("only one score per sample, metric and repeat is allowed")
        case_ids = {case.id for case in self.cases}
        if len(case_ids) != len(self.cases):
            raise ValueError("case ids must be unique within a run")
        if case_ids and (missing := sorted({s.test_case_id for s in self.samples} - case_ids)):
            raise ValueError(f"samples reference unknown case ids: {missing}")
        return self


class RunSummary(_Model):
    """A stored run without its samples and scores."""

    id: str
    created_at: AwareDatetime
    name: str | None
    config_hash: str
    n_samples: _Count
    n_scores: _Count
    complete: bool

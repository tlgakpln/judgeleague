"""judgeleague.yaml: the dataset, app and metrics of an evaluation, validated.

Each metric may set threshold (score needed to pass), min_pass_rate and critical. There are no
metric weights or aggregate scores on purpose: one mixed number hides which metric broke.
The app's module is imported and run, so only use a file you trust.
"""

import re
import sys
from importlib import import_module
from pathlib import Path
from typing import Annotated, cast
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from judgeleague.apps import prompt_app
from judgeleague.core.cache import Cache
from judgeleague.core.dataset import load_dataset
from judgeleague.core.runner import App
from judgeleague.core.types import TestCase
from judgeleague.metrics.base import BaseMetric, create_metric
from judgeleague.providers.base import HTTPProvider
from judgeleague.providers.factory import create_provider

DEFAULT_CONFIG = "judgeleague.yaml"
_SECRET_KEYS = {"api_key", "apikey", "api-key", "key", "token", "secret", "password"}
_Share = Annotated[float, Field(ge=0, le=1)]
_Seconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]
_AtLeastOne = Annotated[int, Field(ge=1)]


class _Section(BaseModel):
    # strict: YAML reads "yes" as true, which must not become 1.
    model_config = ConfigDict(extra="forbid", strict=True)


class _ProviderEntry(_Section):
    id: str
    base_url: str | None = None
    api_key_env: str | None = None
    price: list[float] | None = None
    cache: bool | None = None
    timeout: _Seconds | None = None
    max_retries: Annotated[int, Field(ge=0)] | None = None
    max_concurrency: _AtLeastOne | None = None
    requests_per_minute: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None

    @field_validator("api_key_env")
    @classmethod
    def _variable_name(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
            raise ValueError("must be the name of an environment variable, not a key")
        return value

    @field_validator("base_url")
    @classmethod
    def _no_credentials(cls, value: str | None) -> str | None:
        if value is not None and urlsplit(value).password is not None:
            raise ValueError("must not hold a password; use api_key_env")
        return value


class _AppEntry(_Section):
    target: str | None = None  # "module:function"
    provider: str | None = None
    prompt: str | None = None
    system: str | None = None

    @model_validator(mode="after")
    def _one_form(self) -> "_AppEntry":
        model = (self.provider, self.prompt, self.system)
        if self.target is None:
            if self.provider is None or self.prompt is None:
                raise ValueError('give "module:function" or provider and prompt')
        elif any(value is not None for value in model):
            raise ValueError("target cannot be combined with provider, prompt or system")
        return self


class _MetricEntry(_Section):
    model_config = ConfigDict(extra="allow", strict=True)  # the rest are the metric's options

    kind: str
    name: str | None = None
    provider: str | None = None
    critical: bool = False
    threshold: _Share | None = None
    min_pass_rate: _Share | None = None


class _DatasetEntry(_Section):
    path: str
    encoding: str = "utf-8-sig"
    columns: dict[str, str] | None = None

    @model_validator(mode="before")
    @classmethod
    def _from_text(cls, value: object) -> object:
        return {"path": value} if isinstance(value, str) else value


class Config(_Section):
    """A judgeleague.yaml file; nothing is imported or connected until a build method runs."""

    dataset: _DatasetEntry
    app: _AppEntry
    providers: dict[str, _ProviderEntry] = {}
    metrics: Annotated[list[_MetricEntry], Field(min_length=1)]
    repeats: _AtLeastOne = 1
    concurrency: _AtLeastOne = 8
    timeout: _Seconds | None = None
    max_cost_usd: _Seconds | None = None
    folder: Path = Field(default=Path("."), exclude=True)  # set by load_config
    source: str = Field(default=DEFAULT_CONFIG, exclude=True)

    @field_validator("app", mode="before")
    @classmethod
    def _short_app(cls, value: object) -> object:
        return {"target": value} if isinstance(value, str) else value

    @field_validator("metrics", mode="before")
    @classmethod
    def _short_metrics(cls, value: object) -> object:
        if not isinstance(value, list):
            return value
        return [{"kind": item} if isinstance(item, str) else item for item in value]

    @model_validator(mode="after")
    def _unique_names(self) -> "Config":
        names = self.metric_names
        if len(set(names)) != len(names):
            raise ValueError(f"metric names must be unique; give them a name: {names}")
        return self

    @property
    def metric_names(self) -> list[str]:
        """Names of the metrics, as they appear in runs."""
        return [m.name or m.kind for m in self.metrics]

    @property
    def critical(self) -> list[str]:
        """Metrics of which a single violation fails the run."""
        return [m.name or m.kind for m in self.metrics if m.critical]

    @property
    def thresholds(self) -> dict[str, float]:
        """Pass thresholds that the file sets."""
        return {m.name or m.kind: m.threshold for m in self.metrics if m.threshold is not None}

    @property
    def min_pass_rates(self) -> dict[str, float]:
        """Minimum pass rates that the file sets."""
        found = {m.name or m.kind: m.min_pass_rate for m in self.metrics}
        return {name: rate for name, rate in found.items() if rate is not None}

    @property
    def dataset_path(self) -> Path:
        """The dataset, relative to the file's folder."""
        return self.folder / self.dataset.path

    def load_cases(self) -> list[TestCase]:
        """The test cases of the dataset."""
        entry = self.dataset
        cases = load_dataset(self.dataset_path, entry.columns, entry.encoding)
        if not cases:
            raise ValueError(f"{self.dataset_path}: the dataset has no test cases")
        return cases

    @property
    def store_path(self) -> Path:
        """Where runs are stored."""
        return self.folder / ".judgeleague" / "runs.db"

    @property
    def lock_path(self) -> Path:
        """The eval.lock of this configuration."""
        return self.folder / "eval.lock"

    def build_app(self) -> tuple[App, list[HTTPProvider]]:
        """Import or build the app; the providers returned must be closed by the caller."""
        if self.app.target is None:
            # The model requires provider and prompt when there is no target.
            named = cast(str, self.app.provider)
            provider = self._provider(named, "app.provider", cached=False)
            try:
                prompt = cast(str, self.app.prompt)
                return prompt_app(provider, prompt, self.app.system), [provider]
            except ValueError as error:
                raise ValueError(f"{self.source}: app.prompt: {error}") from error
        module, _, attribute = self.app.target.partition(":")
        where = f"{self.source}: app"
        if not module or not attribute:
            raise ValueError(f'{where}: {self.app.target!r} is not "module:function"')
        sys.path.insert(0, str(self.folder.resolve()))
        try:
            found = import_module(module)
            for part in attribute.split("."):
                found = getattr(found, part)
        except Exception as error:
            kind = type(error).__name__
            raise ValueError(f"{where}: cannot load {self.app.target}: {kind}: {error}") from error
        if not callable(found):
            raise ValueError(f"{where}: {self.app.target} is not callable")
        return found, []

    def build_metrics(self) -> tuple[list[BaseMetric], list[HTTPProvider]]:
        """Build the metrics and their judges; the caller must close the providers."""
        metrics, judges = [], {}
        for index, entry in enumerate(self.metrics):
            where = f"metrics.{index}"
            options = dict(entry.model_extra or {})
            if entry.name is not None:
                options["name"] = entry.name
            if entry.provider is not None:
                if entry.provider not in judges:
                    judges[entry.provider] = self._provider(
                        entry.provider, f"{where}.provider", cached=True
                    )
                options["provider"] = judges[entry.provider]
            try:
                metrics.append(create_metric(entry.kind, **options))
            except ValueError as error:
                raise ValueError(f"{self.source}: {where}: {error}") from error
        return metrics, list(judges.values())

    def _provider(self, name: str, where: str, *, cached: bool) -> HTTPProvider:
        """A provider from a name under providers or "kind:model" text."""
        entry = self.providers.get(name) or _ProviderEntry(id=name)
        if name not in self.providers and ":" not in name:
            hint = f"write kind:model, such as ollama:{name}"
            raise ValueError(f"{self.source}: {where}: {name!r} is not under providers; {hint}")
        options = entry.model_dump(exclude_none=True, exclude={"id", "cache"})
        if cached if entry.cache is None else entry.cache:
            folder = self.folder / ".judgeleague"
            options["cache"] = Cache(folder / "cache")
        try:
            return create_provider(entry.id, **options)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{self.source}: {where}: {error}") from error


class _Loader(yaml.SafeLoader):
    """SafeLoader that refuses a repeated key instead of keeping the last one."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key, _ in node.value:
            if key.value in seen if isinstance(key, yaml.ScalarNode) else False:
                raise yaml.MarkedYAMLError(
                    problem=f"repeated key {key.value!r}", problem_mark=key.start_mark
                )
            if isinstance(key, yaml.ScalarNode):
                seen.add(key.value)
        return super().construct_mapping(node, deep)


def _refuse_secrets(data: dict, source: str) -> None:
    """An API key has no place in a file that is meant to be committed."""
    sections = {"app": data.get("app")}
    for label in ("providers", "metrics"):
        items = data.get(label)
        if isinstance(items, dict):
            sections |= {f"{label}.{name}": item for name, item in items.items()}
        elif isinstance(items, list):
            sections |= {f"{label}.{i}": item for i, item in enumerate(items)}
    for where, section in sections.items():
        for key in section if isinstance(section, dict) else ():
            if str(key).lower() in _SECRET_KEYS:
                raise ValueError(
                    f"{source}: {where}.{key}: an API key must not be written in this file; "
                    "put it in an environment variable and name it with api_key_env under providers"
                )


def load_config(path: str | Path = DEFAULT_CONFIG) -> Config:
    """Read and validate a judgeleague.yaml; errors name the file and the key."""
    path = Path(path)
    try:
        data = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=_Loader)  # noqa: S506
    except FileNotFoundError:
        raise ValueError(f"{path}: no such configuration file") from None
    except yaml.MarkedYAMLError as error:
        # The message without the quoted source line, which may hold a secret.
        line = f" in line {error.problem_mark.line + 1}" if error.problem_mark else ""
        raise ValueError(f"{path}: not valid YAML{line}: {error.problem}") from None
    except (yaml.YAMLError, UnicodeError) as error:
        raise ValueError(f"{path}: not valid YAML ({type(error).__name__})") from None
    if not isinstance(data, dict) or not all(isinstance(key, str) for key in data):
        raise ValueError(f"{path}: expected keys such as dataset, app and metrics")
    _refuse_secrets(data, str(path))
    if hidden := [key for key in ("folder", "source") if key in data]:
        raise ValueError(f"{path}: {hidden[0]}: unknown key")
    try:
        return Config.model_validate({**data, "folder": path.parent, "source": str(path)})
    except ValidationError as error:
        problems = []
        for item in error.errors():
            key = ".".join(str(part) for part in item["loc"])
            text = "unknown key" if item["type"] == "extra_forbidden" else item["msg"]
            problems.append(f"{key}: {text}" if key else text)
        raise ValueError(f"{path}: {'; '.join(problems)}") from None

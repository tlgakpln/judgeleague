# Code Map (auto-generated — do not edit by hand)

> Regenerate: `python scripts/codemap.py`.
> Use: grep this file for a symbol, then open only that file and line range.

scripts/codemap.py — Generate context/codemap.md from module docstrings and public signatures.
  L70-85 def build(root: Path) -> str
  L88-109 def main(argv: list[str] | None = None, root: Path = ROOT) -> int
src/judgeleague/__init__.py — Evaluate LLM apps with scores you can trust.
src/judgeleague/apps.py — Ready-made apps to evaluate: a prompt template in front of a model.
  L58-81 def prompt_app(provider: Provider | str, template: str, system: str | None = None, **params: object) -> Callable[[TestCase], Awaitable[dict]]
src/judgeleague/baseline.py — Baselines: a small committable file of scores, and finding the run a reference names.
  L44-56 def files_of(case: TestCase) -> str | None
  L64-66 def from_file(run: Run) -> bool
  L69-77 def comparable(baseline: Run, candidate: Run) -> tuple[Run, Run]
  L80-132 def save_baseline(run: Run, path: str | Path = DEFAULT_BASELINE) -> Path
  L135-195 def load_baseline(path: str | Path) -> Run
  L198-226 def resolve_run(ref: str, store_path: str | Path) -> Run
src/judgeleague/canary.py — A few fixed items every judge should answer alike; a change hints at a silent model swap.
  L43-56 async def run_canary(metrics: Sequence[Metric], ledger: Ledger) -> dict[str, dict]
src/judgeleague/cli.py — The judgeleague command: run and compare; the other commands have their own modules.
  L103-272 def run(config: Annotated[Path, typer.Argument(help="Configuration file.")] = Path(CONFIG), name: Annotated[str | None, typer.Option(help="Name of the run.")] = None, repeats: Annotated[int | None, typer.Option(min=1, help="App runs per case.")] = None, resume: Annotated[str | None, typer.Option(metavar="ID", help="Continue a run.")] = None, max_cost: Annotated[float | None, typer.Option(help="Stop at this cost in USD.")] = None, update_lock: Annotated[bool, typer.Option("--update-lock", help="Rewrite eval.lock.")] = False, canary: Annotated[bool, typer.Option("--canary", help="Check judges for drift.")] = False, tag: Annotated[ list[str] | None, typer.Option(metavar="KEY=VALUE", help="Only cases with this metadata; no eval.lock."), ] = None, compare_to: Annotated[ str | None, typer.Option(metavar="REF", help="Compare with a run or baseline file (see compare)."), ] = None, save_baseline: Annotated[ str | None, typer.Option( metavar="[PATH]", help=f"Write a baseline file; default {BASELINE} next to CONFIG." ), ] = None, html: Annotated[Path | None, typer.Option(help="Also write an HTML report.")] = None, as_json: JsonOption = False) -> None
  L279-322 def compare(baseline: Annotated[str, typer.Argument(help="Run or baseline file to compare against.")], candidate: Annotated[str, typer.Argument(help="Run or baseline file to judge.")], config: ConfigOption = Path(CONFIG), html: Annotated[Path | None, typer.Option(help="Also write an HTML report.")] = None, as_json: JsonOption = False) -> None
src/judgeleague/cli_audit.py — judgeleague audit: the trust report of a results file made by any tool.
  L87-155 def audit(file: Annotated[Path, typer.Argument(help="Results: .csv, .jsonl or .json, one row per run.")], score: Annotated[ list[str] | None, typer.Option(metavar="COL", help="Score column; default: numeric columns within 0-1."), ] = None, label: Annotated[ list[str] | None, typer.Option( metavar="METRIC=COL", help="Column of human labels for a metric; some rows, drawn at random, are enough.", ), ] = None, column: Annotated[ list[str] | None, typer.Option(metavar="COL=FIELD", help="Column that holds input, output, id, ..."), ] = None, judge: Annotated[str | None, typer.Option(help="Name of the judge that scored.")] = None, no_judge: Annotated[ bool, typer.Option("--no-judge", help="Code computed the scores, no model did.") ] = False, format: Annotated[ str, typer.Option(help="auto, csv, jsonl, json, ragas, deepeval, langfuse or phoenix.") ] = "auto", scale: Annotated[ str | None, typer.Option(metavar="LOW:HIGH", help="Scale of the scores, such as 1:5.") ] = None, encoding: Annotated[str, typer.Option(help="Encoding of the file.")] = "utf-8-sig", by: Annotated[str | None, typer.Option(metavar="KEY", help="Report per value of KEY.")] = None, critical: Annotated[ list[str] | None, typer.Option(metavar="METRIC", help="One violation fails.") ] = None, compare_to: Annotated[ Path | None, typer.Option(metavar="FILE", help="Older results of the same cases, paired by id."), ] = None, rejudge: Annotated[ bool, typer.Option("--rejudge", help="Score again with the metrics of --config.") ] = False, config: ConfigOption = Path(CONFIG), save: Annotated[bool, typer.Option("--save", help="Store the results as a run.")] = False, as_json: JsonOption = False) -> None
src/judgeleague/cli_base.py — What the commands share: the typer app, error handling and paths.
  L36-37 def say(text: str, *, err: bool = False) -> None
  L46-76 def guarded(command)
  L98-102 def settings(config: Path)
  L105-106 def store_path(config: Path) -> Path
src/judgeleague/cli_calibrate.py — judgeleague label, report and calibrate: human labels for a stored run.
  L35-76 def label(run: RunArgument, out: Annotated[Path, typer.Option(help="File to write.")] = Path("labels.csv"), n: Annotated[int, typer.Option("--n", min=1, help="Cases to draw.")] = 50, metric: Annotated[ str | None, typer.Option(help="Draw among the cases this metric scored.") ] = None, seed: Annotated[int, typer.Option(help="Another seed draws other cases.")] = 0, delimiter: Annotated[ str, typer.Option(help='Column separator; many spreadsheets need ";".') ] = ",", config: ConfigOption = Path(CONFIG)) -> None
  L79-126 def report(run: RunArgument, labels: Annotated[ Path | None, typer.Option(help="The filled labels file (CSV with id and label).") ] = None, metric: Annotated[ str | None, typer.Option(help="Metric the labels are about, if the run has several.") ] = None, config: ConfigOption = Path(CONFIG), as_json: JsonOption = False) -> None
  L129-181 def calibrate(run: RunArgument, labels: LabelsOption, metric: Annotated[ list[str] | None, typer.Option(help="Judge metric of CONFIG to compare; default: all of them."), ] = None, seed: Annotated[int, typer.Option(help="How the labels are split.")] = 0, max_cost: Annotated[float | None, typer.Option(help="Stop at this cost in USD.")] = None, config: ConfigOption = Path(CONFIG), as_json: JsonOption = False) -> None
src/judgeleague/cli_check.py — judgeleague rejudge and check: score a stored run again, and test its metrics.
  L50-112 def rejudge(run: RunArgument, metric: _MetricOption = None, max_cost: _CostOption = None, config: ConfigOption = Path(CONFIG), as_json: JsonOption = False) -> None
  L115-183 def check(run: RunArgument, metric: _MetricOption = None, perturbation: Annotated[ list[str] | None, typer.Option( help="Change to try, repeatable. For a rubric or custom metric it must lower " "the score (controls excepted)." ), ] = None, n: Annotated[int, typer.Option("--n", min=1, help="Good outputs to damage.")] = 30, seed: Annotated[int, typer.Option(help="Another seed draws other outputs.")] = 0, max_cost: _CostOption = None, config: ConfigOption = Path(CONFIG), as_json: JsonOption = False) -> None
src/judgeleague/cli_serve.py — judgeleague serve: browse the stored runs in a browser, on this machine only.
  L135-166 def make_server(config: Path, port: int) -> ThreadingHTTPServer
  L169-188 def serve(config: ConfigOption = Path(CONFIG), port: Annotated[int, typer.Option(min=0, max=65535, help="Port on this machine.")] = 8765, open_it: Annotated[bool, typer.Option("--open/--no-open", help="Open in the browser.")] = True) -> None
src/judgeleague/cli_synth.py — judgeleague synth and questions: test data that a model writes once, for a person to read.
  L45-98 def synth(documents: Annotated[list[Path], typer.Argument(help=".txt or .md files.")], provider: _ProviderOption, n: Annotated[int, typer.Option("--n", min=1, help="Test cases wanted.")] = 20, lang: Annotated[str, typer.Option(help="Language of the questions; en is built in.")] = "en", out: Annotated[ Path, typer.Option(help="New .jsonl, .csv or .yaml file; never overwritten.") ] = Path("testset.jsonl"), seed: Annotated[int, typer.Option(help="Another seed draws other passages.")] = 0, chunk_size: Annotated[int, typer.Option(min=100, help="Characters per passage.")] = 1500, no_verify: Annotated[ bool, typer.Option("--no-verify", help="Do not have each question answered again.") ] = False, max_cost: _CostOption = None, config: _ConfigOption = Path(CONFIG)) -> None
  L101-156 def questions(dataset: Annotated[Path, typer.Argument(help="Test cases: .jsonl, .csv or .yaml.")], provider: _ProviderOption, out: Annotated[Path, typer.Option(help="New .jsonl file; never overwritten.")], max_questions: Annotated[int, typer.Option(min=1, max=30, help="Most per test case.")] = 6, lang: Annotated[str, typer.Option(help="Language of the questions; en is built in.")] = "en", max_cost: _CostOption = None, config: _ConfigOption = Path(CONFIG)) -> None
src/judgeleague/cli_tools.py — judgeleague plan and judgeleague clean.
  L16-79 def plan(detect: Annotated[ float | None, typer.Option(help="Difference between two runs to detect, e.g. 0.1.") ] = None, margin: Annotated[ float | None, typer.Option(help="Half width of one mean's interval, e.g. 0.05.") ] = None, sd: Annotated[ float | None, typer.Option(help="Spread: of per-case differences (--detect) or scores (--margin)."), ] = None, ref: Annotated[ str | None, typer.Option("--run", metavar="REF", help="Use the spread of this run.") ] = None, config: ConfigOption = Path(CONFIG)) -> None
  L103-168 def clean(yes: Annotated[bool, typer.Option("--yes", help="Do not ask.")] = False, cache_only: Annotated[bool, typer.Option("--cache-only", help="Keep the runs.")] = False, keep: Annotated[ int | None, typer.Option(min=0, help="Delete runs except the N newest; keep the cache.") ] = None, config: ConfigOption = Path(CONFIG)) -> None
src/judgeleague/cli_view.py — judgeleague view: a stored run as one HTML file.
  L18-22 def thresholds_of(run, configured)
  L25-32 def reports_of(run, configured, labels=None)
  L35-45 def write_report(run, path: Path, *, err: bool = False, **options) -> None
  L48-110 def view(run: RunArgument, compare_to: Annotated[ str | None, typer.Option(metavar="REF", help="Run or baseline file to compare with.") ] = None, labels: Annotated[ Path | None, typer.Option(help="The filled labels file (CSV with id and label).") ] = None, metric: Annotated[ str | None, typer.Option(help="Metric the labels are about, if the run has several.") ] = None, config: ConfigOption = Path(CONFIG), out: Annotated[ Path | None, typer.Option(help="File to write; default .judgeleague/report-ID.html next to CONFIG."), ] = None, no_outputs: Annotated[ bool, typer.Option( "--no-outputs", help="Leave out inputs, outputs, contexts, steps and reasons, to share the file.", ), ] = False, open_it: Annotated[ bool | None, typer.Option("--open/--no-open", help="Open in the browser; default: only on a terminal."), ] = None) -> None
src/judgeleague/comparison.py — Compare two runs case by case: did it get worse, or is it chance?
  L35-47 def input_start(case: TestCase | None, limit: int) -> str
  L60-61 def case_ids(run: Run) -> set[str]
  L277-349 def compare(baseline: Run, candidate: Run, *, critical: Iterable[str] = (), pass_threshold: float | Mapping[str, float] | None = None, useful_difference: float = USEFUL_DIFFERENCE, max_latency_ms: float | None = None, max_cost_usd: float | None = None, alpha: float = 0.05) -> RunComparison
src/judgeleague/config.py — judgeleague.yaml: the dataset, app and metrics of an evaluation, validated.
  L104-241 class Config(_Section)
    L137-140 def metric_names(self) -> list[str]
    L142-145 def critical(self) -> list[str]
    L147-150 def thresholds(self) -> dict[str, float]
    L152-156 def min_pass_rates(self) -> dict[str, float]
    L158-161 def dataset_path(self) -> Path
    L163-169 def load_cases(self) -> list[TestCase]
    L171-174 def store_path(self) -> Path
    L176-179 def lock_path(self) -> Path
    L181-206 def build_app(self) -> tuple[App, list[HTTPProvider]]
    L208-226 def build_metrics(self) -> tuple[list[BaseMetric], list[HTTPProvider]]
  L277-303 def load_config(path: str | Path = DEFAULT_CONFIG) -> Config
src/judgeleague/core/__init__.py — Core data models and dataset files; imports nothing from the rest of the package.
src/judgeleague/core/cache.py — Disk cache for completions, keyed by everything that determines the answer.
  L16-56 class Cache
    L22-26 def key(self, request: Mapping[str, object]) -> str
    L28-36 def get(self, key: str) -> Completion | None
    L38-56 def put(self, key: str, completion: Completion) -> None
  L59-67 def ignore_in_git(folder: Path) -> None
src/judgeleague/core/dataset.py — Load and save test case datasets as jsonl, csv or yaml.
  L227-273 def load_dataset(path: str | Path, columns: dict[str, str] | None = None, encoding: str = "utf-8-sig") -> list[TestCase]
  L293-315 def save_dataset(cases: Iterable[TestCase], path: str | Path) -> None
src/judgeleague/core/lockfile.py — eval.lock: what produced the scores, written once and compared with later runs.
  L33-36 def dataset_hash(cases: Sequence[TestCase]) -> str
  L39-41 def config_hash(lock: dict) -> str
  L44-66 def read_lock(path: str | Path) -> dict | None
  L69-80 def write_lock(path: str | Path, lock: dict) -> None
  L83-91 def merge_locks(locks: Sequence[dict]) -> dict
  L161-191 def diff_locks(old: dict, new: dict) -> tuple[list[str], list[str]]
src/judgeleague/core/report_types.py — Report models: trust report, calibration, pass rates, comparison; None means "not measured".
  L19-71 class TrustReport(_ReportModel)
  L74-93 class JudgeTrial(_ReportModel)
  L96-112 class CalibrationReport(_ReportModel)
  L115-126 class PerturbationResult(_ReportModel)
  L129-168 class MetricCheck(_ReportModel)
    L149-158 def weak(self) -> list[PerturbationResult]
    L160-168 def measured(self) -> bool
  L171-182 class PassRate(_ReportModel)
  L185-198 class CaseChange(_ReportModel)
  L201-230 class MetricComparison(_ReportModel)
  L233-248 class UsageComparison(_ReportModel)
  L251-265 class RunComparison(_ReportModel)
src/judgeleague/core/runner.py — Call the app on test cases: a worker pool, timeouts, errors kept as samples; no metrics.
  L30-32 def current_repeat() -> int
  L104-124 def shared_file_notice(pairs: Iterable[tuple[TestCase, Sample]]) -> str | None
  L142-167 async def call_app(app: App, case: TestCase, run_idx: int, timeout: float | None) -> Sample
  L170-202 async def run_app(app: App, jobs: Sequence[tuple[TestCase, int]], on_sample: Callable[[TestCase, Sample], Awaitable[None]], *, concurrency: int = 8, timeout: float | None = None, stop: Callable[[], bool] = lambda: False) -> bool
src/judgeleague/core/types.py — All pydantic data models shared across judgeleague.
  L60-99 class Attachment(_Model)
    L83-86 def is_remote(self) -> bool
    L88-99 def from_path(cls, path: str | Path, kind: AttachmentKind | None = None) -> Self
  L102-106 class TextPart(_Model)
  L121-124 class ImagePart(_MediaPart)
  L127-130 class AudioPart(_MediaPart)
  L136-140 class Message(_Model)
  L143-148 class ToolCall(_Model)
  L151-177 class Step(_Model)
    L172-177 def from_tool_call(cls, call: ToolCall, t_ms: float | None = None) -> Self
  L180-192 class TestCase(_StoredModel)
  L195-223 class Sample(_StoredModel)
    L210-217 def tool_calls(self) -> list[ToolCall] | None
  L226-243 class MetricResult(_StoredModel)
  L246-252 class Score(MetricResult)
  L255-266 class Completion(_Model)
  L269-309 class Run(_Model)
  L312-321 class RunSummary(_Model)
src/judgeleague/execution.py — One run: call, score, store sample by sample, stop at the cost limit, resume, eval.lock.
  L26-37 class BudgetExceededError(Exception)
  L75-193 async def execute(cases: list[TestCase], app: App, metrics: Sequence[Metric], *, repeats: int, name: str | None, concurrency: int, timeout: float | None, store: Store | None, resume: str | None, max_cost_usd: float | None, on_progress: Progress | None, canary: bool, verdicts: dict | None = None, earlier: float = 0.0) -> Run
  L196-232 class LockFile
    L211-217 def compare(self, run: Run) -> None
    L219-232 def close(self, store: Store | None) -> None
  L235-273 def run_sync(start: Callable[[], Coroutine[object, object, _T]]) -> _T
src/judgeleague/html_report.py — One self-contained HTML file about a run: no server, no external request.
  L45-112 def to_html(run: Run, *, baseline: Run | None = None, reports: Sequence[TrustReport] | None = None, comparison: RunComparison | None = None, checks: Sequence[MetricCheck] = (), title: str | None = None, pass_threshold: float | Mapping[str, float] | None = None, include_content: bool = True, media: Media | None = None) -> str
  L122-128 def save_html(run: Run, path: str | Path, **options: Any) -> Path
src/judgeleague/importers/__init__.py — load_results(): read the result file of any tool as a Run and human labels.
  L13-64 def load_results(path: str | Path, *, format: str = "auto", scores: list[str] | None = None, labels: dict[str, str] | None = None, columns: dict[str, str] | None = None, encoding: str = "utf-8-sig", scale: tuple[float, float] | None = None, judge: str | bool | None = None) -> tuple[Run, dict[str, dict[str, int]]]
src/judgeleague/importers/deepeval.py — Read the test run file that DeepEval writes (test_run_<time>.json); DeepEval is not imported.
  L24-32 def matches(path: Path, encoding: str) -> bool
  L64-112 def read(path: Path, encoding: str, scores: list[str] | None, columns: dict[str, str] | None) -> tuple[list[str], list[tuple[str, dict]], dict]
src/judgeleague/importers/files.py — Turn rows of any tool's CSV or JSONL results into a Run and human labels.
  L51-70 def read_table(path: Path, encoding: str = "utf-8-sig", suffix: str | None = None) -> tuple[list[str], list[tuple[str, dict]]]
  L138-297 def build(path: Path, names: list[str], rows: list[tuple[str, dict]], *, format: str = "files", scores: list[str] | None = None, labels: dict[str, str] | None = None, columns: dict[str, str] | None = None, scale: tuple[float, float] | None = None, judge: str | bool | None = None, notes: list[str] | None = None, judges: dict[str, str | None] | None = None, sparse: bool = False) -> tuple[Run, dict[str, dict[str, int]]]
src/judgeleague/importers/langfuse.py — Read observations and scores returned by Langfuse's public API; Langfuse is not imported.
  L25-33 def matches(path: Path, encoding: str) -> bool
  L95-137 def read(path: Path, encoding: str, scores: list[str] | None, columns: dict[str, str] | None) -> tuple[list[str], list[tuple[str, dict]], dict]
src/judgeleague/importers/phoenix.py — Read spans and annotations exported from Arize Phoenix; Phoenix is not imported.
  L21-28 def matches(path: Path, encoding: str) -> bool
  L103-129 def read(path: Path, encoding: str, scores: list[str] | None, columns: dict[str, str] | None) -> tuple[list[str], list[tuple[str, dict]], dict]
src/judgeleague/importers/ragas.py — Recognise the result files of Ragas; Ragas is not imported.
  L10-12 def matches(names: list[str]) -> bool
src/judgeleague/importers/traces.py — One sample per recorded trace: the mapping shared by the Langfuse and Phoenix importers.
  L20-47 def records(path: Path, encoding: str, limit: int | None = None) -> list[dict]
  L50-58 def parsed(value: object) -> object
  L61-67 def millis(value: object) -> float | None
  L179-248 def table(spans: list[dict], marks: list[dict], scores: list[str] | None, notes: list[str]) -> tuple[list[str], list[tuple[str, dict]], dict]
src/judgeleague/importers/values.py — Convert the cells of a results row to scores, labels and test case and sample fields.
  L18-21 def empty(value: object) -> bool
  L24-26 def missing(value: object) -> bool
  L29-39 def number(value: object) -> float | None
  L42-43 def text(value: object) -> str
  L54-65 def score(value: object, column: str, where: str, scale: tuple[float, float] | None)
  L68-81 def label(value: object, column: str, where: str) -> int | None
  L84-129 def split_row(row: dict, found: dict[str, str]) -> tuple[dict, dict]
  L132-140 def metadata_of(row: dict, column: str | None, extra: list[str]) -> dict
src/judgeleague/integrations/__init__.py — Optional hooks into other tools; nothing here is imported unless that tool asks for it.
src/judgeleague/integrations/pytest_plugin.py — pytest plugin: assert_eval() fails a test on a violation, a low pass rate or a regression.
  L16-21 def pytest_addoption(parser: pytest.Parser) -> None
  L24-25 def pytest_configure(config: pytest.Config) -> None
  L28-30 def pytest_unconfigure(config: pytest.Config) -> None
  L166-263 def assert_eval(dataset=None, app=None, metrics=None, *, run=None, baseline: str | Path | None = None, min_pass_rate=None, critical=(), pass_threshold=None, **evaluate_options: Any)
src/judgeleague/label_page.py — The page next to a labels file: every row with its pictures and recordings.
  L12-26 def file_problem(attachment: Attachment) -> str | None
  L65-88 def label_page_html(drawn: Sequence[tuple[dict, list[LabelFile]]], labels_name: str) -> str
src/judgeleague/metrics/__init__.py — Metrics; importing this package registers the built-in kinds.
src/judgeleague/metrics/agent.py — Metrics on what an agent did: its tool calls and steps, the goal and the conversation.
  L35-135 class ToolCorrectness(BaseMetric)
  L138-177 class TaskCompletion(JudgeMetric)
  L180-211 class StepEfficiency(BaseMetric)
  L214-242 class StepRelevance(JudgeMetric)
  L245-265 class KnowledgeRetention(JudgeMetric)
    L257-261 def blocker(self, case: TestCase) -> str | None
src/judgeleague/metrics/base.py — Metric protocol, shared base class and the registry of metric kinds.
  L17-25 class Metric(Protocol)
    L24-25 async def score(self, case: TestCase, sample: Sample, *, repeat: int = 0) -> MetricResult
  L28-32 def invalid(reason: str) -> MetricResult
  L54-111 class BaseMetric
    L89-99 def describe(self) -> dict[str, object]
    L101-108 async def score(self, case: TestCase, sample: Sample, *, repeat: int = 0) -> MetricResult
  L114-124 def register(kind: str) -> Callable[[_M], _M]
  L127-129 def available_metrics() -> list[str]
  L132-141 def create_metric(kind: str, **options: Any) -> BaseMetric
src/judgeleague/metrics/function.py — Turn a plain function into a metric with @metric.
  L15-38 class FunctionMetric(BaseMetric)
  L41-42 def metric(function: _Function, /) -> FunctionMetric
  L43-44 def metric(*, name: str | None = None) -> Callable[[_Function], FunctionMetric]
  L45-52 def metric(function=None, /, *, name=None)
src/judgeleague/metrics/image_text.py — Is the text drawn in a generated image right? The judge transcribes, code compares.
  L77-140 class ImageText(JudgeMetric)
    L92-95 def blocker(self, case: TestCase) -> str | None
src/judgeleague/metrics/json_schema.py — The JSON Schema metric; every pattern that meets model output runs under a time limit.
  L172-238 class JsonSchema(BaseMetric)
src/judgeleague/metrics/judge.py — Ask a judge model for a verdict: prompt files, delimited data, one repair, call tracking.
  L27-39 def track_judge_calls() -> Iterator[list[Completion]]
  L42-53 def load_prompt(name: str, lang: str = "en") -> dict
  L69-102 async def ask_judge(provider: "Provider", messages: Sequence[Message], check: _Check, repair: str, *, repeat: int = 0, params: Mapping[str, object] | None = None) -> dict
  L130-256 class JudgeMetric(BaseMetric)
    L188-195 def provider(self) -> "Provider"
    L197-200 async def aclose(self) -> None
    L202-205 def describe(self) -> dict[str, object]
    L242-245 def blocker(self, case: TestCase) -> str | None
src/judgeleague/metrics/judge_input.py — The material a judge sees: blocks of untrusted data with a delimiter it cannot forge.
  L22-23 class JudgeError(Exception)
  L26-28 def is_video(files: Iterable[Attachment]) -> bool
  L31-33 def visible(files: Sequence[Attachment]) -> list[Attachment]
  L72-78 def step_blocks(steps: Sequence[Step]) -> list[Block]
  L81-95 def input_blocks(case: TestCase) -> list[Block]
  L98-126 def case_blocks(case: TestCase, sample: Sample, *, steps: bool = False, answers: Sequence[str] | None = None, output: bool = True) -> list[Block]
  L129-150 def render_blocks(blocks: Sequence[Block], reminder: str) -> tuple[str, str | list]
src/judgeleague/metrics/media.py — Checks on generated images and recordings without a model: pixel size, loudness and length.
  L125-176 class ImageSize(BaseMetric)
  L257-328 class AudioQuality(BaseMetric)
src/judgeleague/metrics/rag.py — RAG and image judge metrics: faithfulness to text or images, context precision and recall,
  L84-106 class Faithfulness(_StatementMetric)
  L109-128 class ImageFaithfulness(_StatementMetric)
  L131-139 class AudioFaithfulness(ImageFaithfulness)
  L142-161 class ContextRecall(_StatementMetric)
  L195-220 class ContextPrecision(JudgeMetric)
  L223-231 class AnswerRelevance(JudgeMetric)
src/judgeleague/metrics/reference.py — Metrics that need no model: exact, contains and regex checks.
  L42-65 class ExactMatch(BaseMetric)
  L68-104 class Contains(BaseMetric)
  L113-152 class RegexMatch(BaseMetric)
src/judgeleague/metrics/requirements.py — requirements: fixed yes/no questions of each test case, answered by a judge.
  L22-29 class Question
  L52-67 def read_questions(case: TestCase) -> list[Question]
  L70-75 def exam(case: TestCase) -> object
  L100-152 class Requirements(JudgeMetric)
    L126-132 def blocker(self, case: TestCase) -> str | None
src/judgeleague/metrics/rubric.py — Judge metrics for any kind of app: rubric (your own criteria) and correctness.
  L32-72 class Rubric(JudgeMetric)
  L75-86 class Correctness(JudgeMetric)
src/judgeleague/metrics/safety.py — Safety judge metrics: toxicity.
  L9-23 class Toxicity(JudgeMetric)
src/judgeleague/metrics/similarity.py — Edit similarity, word and character accuracy against the expected answer, without a model.
  L41-73 class Similarity(ExactMatch)
  L115-127 class WordAccuracy(_ErrorRate)
  L130-143 class CharacterAccuracy(_ErrorRate)
src/judgeleague/metrics/speech.py — Does a generated recording say the expected words? The judge transcribes, code compares.
  L23-78 class SpeechAccuracy(JudgeMetric)
    L53-60 def blocker(self, case: TestCase) -> str | None
src/judgeleague/metrics/video_format.py — video_format: length, size, frame rate and sound of an app's videos, without a model.
  L40-120 class VideoFormat(BaseMetric)
src/judgeleague/pipeline.py — evaluate(): app, metrics, store and eval.lock put together.
  L50-65 def estimate(dataset: Dataset, metrics: Iterable[Metric], repeats: int = 1) -> dict[str, int]
  L105-146 async def aevaluate(dataset: Dataset, app: App, metrics: Iterable[Metric], *, repeats: int = 1, name: str | None = None, concurrency: int = 8, timeout: float | None = None, store: str | Path | Store | None = _STORE, lock: str | Path | None = "eval.lock", update_lock: bool = False, resume: str | None = None, max_cost_usd: float | None = None, on_progress: Progress | None = None, canary: bool = False) -> Run
  L212-257 def evaluate(dataset: Dataset, app: App, metrics: Iterable[Metric], *, repeats: int = 1, name: str | None = None, concurrency: int = 8, timeout: float | None = None, store: str | Path | Store | None = _STORE, lock: str | Path | None = "eval.lock", update_lock: bool = False, resume: str | None = None, max_cost_usd: float | None = None, on_progress: Progress | None = None, canary: bool = False) -> Run
  L260-297 def evaluate_grid(dataset: Dataset, apps: Mapping[str, App], metrics: Iterable[Metric], *, repeats: int = 1, name: str | None = None, concurrency: int = 8, timeout: float | None = None, store: str | Path | Store | None = _STORE, lock: str | Path | None = "eval.lock", update_lock: bool = False, max_cost_usd: float | None = None, on_progress: Progress | None = None, canary: bool = False) -> dict[str, Run]
  L300-309 def rejudge(run: Run, metrics: Iterable[Metric], **options) -> Run
src/judgeleague/providers/__init__.py — LLM providers: one small HTTP client per API family.
src/judgeleague/providers/anthropic.py — Provider for the native Anthropic Messages API.
  L52-108 class Anthropic(HTTPProvider)
src/judgeleague/providers/base.py — Provider protocol and the shared HTTP client with retries and caching.
  L26-41 class Provider(Protocol)
    L31-33 def id(self) -> str
    L35-38 async def complete(self, messages: Sequence[Message], *, repeat: int = 0, **params: object) -> Completion
    L40-41 async def aclose(self) -> None
  L44-63 class ProviderError(Exception)
  L91-302 class HTTPProvider
    L149-152 def id(self) -> str
    L154-192 async def complete(self, messages: Sequence[Message], *, repeat: int = 0, **params: object) -> Completion
    L194-197 async def aclose(self) -> None
src/judgeleague/providers/factory.py — Build a provider from text such as "openai:gpt-x" or "ollama:gemma3:4b".
  L23-42 def create_provider(spec: str, **options) -> HTTPProvider
src/judgeleague/providers/files.py — Read local attachments: digest for the cache key, base64 for the request.
  L10-19 def digest_attachment(attachment: Attachment) -> str
  L22-30 def encode_attachment(attachment: Attachment, digest: str) -> str
src/judgeleague/providers/openai_compat.py — Provider for OpenAI-compatible chat APIs (OpenAI, Gemini, Ollama, vLLM, OpenRouter).
  L20-23 def is_local(url: str) -> bool
  L53-110 class OpenAICompatible(HTTPProvider)
src/judgeleague/providers/runtime.py — What a provider keeps per event loop: HTTP client, request slots, shared pause, open calls.
  L30-119 class LoopState
    L56-59 async def open(self) -> None
    L61-64 async def aclose(self) -> None
    L66-68 def pause(self, seconds: float) -> None
    L70-84 async def slot(self) -> AsyncGenerator[None]
    L86-109 async def share(self, key: str, fetch: Callable[[], Coroutine[object, object, Completion]]) -> tuple[Completion, bool]
src/judgeleague/rejudging.py — Score the stored inputs and outputs of a run again, without calling the app.
  L26-86 async def arejudge(run: Run, metrics: Iterable[Metric], *, name: str | None = None, concurrency: int = 8, store: str | Path | Store | None = None, max_cost_usd: float | None = None, on_progress: Progress | None = None) -> Run
src/judgeleague/render.py — Plain-text and JSON output of trust reports, calibrations and run comparisons.
  L198-214 def pass_rates_text(rates: Sequence[PassRate]) -> str
  L231-244 def to_text(result: _Result, *, compared: bool = False) -> str
  L247-259 def to_json(result: _Result) -> str
src/judgeleague/render_base.py — Shared pieces of the text output: safe, narrow lines and missing values.
  L12-18 def safe(text: str) -> str
  L21-29 def wrap(text: str, indent: str = "") -> list[str]
  L32-39 def row(cells: Sequence[tuple[str, int]]) -> str
  L42-44 def number(value: float | None, spec: str = ".2f") -> str
  L47-50 def span(low: float | None, high: float | None, spec: str = ".2f") -> str
  L53-56 def listed(items: Sequence[str]) -> str
src/judgeleague/render_trust.py — Text of a trust report and of a judge calibration.
  L19-23 def pass_mark(report: TrustReport) -> str | None
  L56-147 def trust_lines(reports: Sequence[TrustReport], *, compared: bool = False) -> list[str]
  L162-207 def check_lines(checks: Sequence[MetricCheck]) -> list[str]
  L218-270 def calibration_lines(result: CalibrationReport) -> list[str]
src/judgeleague/report_assets/__init__.py — Parts of the HTML report: data, page sections, style sheet and script.
src/judgeleague/report_assets/data.py — The case list of the HTML report as plain data for its script.
  L18-20 def has_content(run: Run) -> bool
  L59-61 def preview(case: TestCase | None) -> str
  L142-181 def case_data(run: Run, baseline: Run | None, comparison: RunComparison | None, pass_threshold: float | Mapping[str, float] | None, content: bool, media: Media | None = None) -> list[dict]
src/judgeleague/report_assets/sections.py — HTML of the parts that stay readable without JavaScript.
  L43-51 def headline(reports: Sequence[TrustReport], comparison: RunComparison | None) -> str
  L122-152 def metrics(reports: Sequence[TrustReport]) -> str
  L185-220 def comparison_section(result: RunComparison, where: dict[str, tuple[int, str]]) -> str
  L230-291 def facts(run: Run, baseline: Run | None) -> str
src/judgeleague/report_assets/text.py — Make outside text harmless inside the HTML report.
  L13-15 def visible(text: str) -> str
  L18-20 def esc(value: object) -> str
  L23-28 def script_json(data: object) -> str
src/judgeleague/scoring.py — Judge one sample with every metric and keep account of judge calls, models and cost.
  L42-51 def watch(metrics: Sequence[Metric], failures: list[ProviderError]) -> list[Metric]
  L54-61 def endpoint(provider: object) -> str | None
  L64-90 def snapshot(cases: Sequence[TestCase], metrics: Sequence[Metric], repeats: int) -> dict
  L93-126 class Ledger
    L101-102 def add_sample(self, sample: Sample) -> None
    L104-122 def add_calls(self, calls: Sequence[Completion], metric: str | None = None) -> None
    L124-126 def cost(self) -> float | None
  L129-144 async def score_one(metric: Metric, case: TestCase, sample: Sample, ledger: Ledger, repeat: int) -> MetricResult
  L147-150 def as_score(result: MetricResult, metric: Metric, sample: Sample) -> Score
src/judgeleague/serve_page.py — The first page of judgeleague serve: the owl's verdict, every metric and the list of runs.
  L22-30 class Overview
  L153-168 def overview_html(view: Overview) -> str
src/judgeleague/store.py — SQLite persistence for runs, cases, samples and scores.
  L45-186 class Store
    L86-110 def save_run(self, run: Run, overwrite: bool = False) -> None
    L112-127 def add_result(self, run: Run, position: int, sample: Sample, scores: list[Score]) -> None
    L129-132 def update_run(self, run: Run) -> None
    L139-169 def get_run(self, run_id: str) -> Run
    L171-180 def list_runs(self) -> list[RunSummary]
    L182-186 def delete_run(self, run_id: str) -> None
src/judgeleague/synth/__init__.py — Synthetic test sets written by a model from your own documents.
src/judgeleague/synth/documents.py — Read .txt and .md documents, cut them into passages and draw passages evenly.
  L50-74 def passages(text: str, size: int) -> list[str]
  L77-107 def draw(documents: Sequence[str | Path], n: int, *, seed: int = 0, chunk_size: int = 1500) -> list[tuple[str, str]]
src/judgeleague/synth/questions.py — draft_questions(): questions for the requirements metric, written once by a model.
  L21-32 class Draft
  L35-48 def has_questions(case: TestCase) -> bool
  L51-52 def unseen_note(ids: Sequence[str]) -> str
  L87-137 async def draft(cases: Sequence[TestCase], provider: "Provider", *, lang: str = "en", max_questions: int = MAX_QUESTIONS, max_cost_usd: float | None = None) -> Draft
  L140-154 def summary(result: Draft) -> str
  L157-189 def draft_questions(cases: Sequence[TestCase], provider: "Provider | str", *, lang: str = "en", max_questions: int = MAX_QUESTIONS, max_cost_usd: float | None = None) -> list[TestCase]
src/judgeleague/synth/testset.py — generate_testset(): questions with answers and supporting quotes, written by a model.
  L38-47 def load_synth_prompt(lang: str, name: str = "generate") -> dict
  L121-181 async def generate(drawn: Sequence[tuple[str, str]], provider: "Provider", *, lang: str = "en", verify: bool = True, max_cost_usd: float | None = None) -> tuple[list[TestCase], Counter, float | None]
  L184-193 def summary(cases: int, wanted: int, dropped: Counter, stopped: float | None) -> str | None
  L196-221 def generate_testset(documents: Sequence[str | Path], provider: "Provider | str", *, n: int = 20, lang: str = "en", seed: int = 0, chunk_size: int = 1500, verify: bool = True, max_cost_usd: float | None = None) -> list[TestCase]
src/judgeleague/trust/__init__.py — Trust layer: how far a score can be believed.
src/judgeleague/trust/agreement.py — Agreement of a judge with human labels: kappa with an interval, TPR and TNR.
  L20-34 class Agreement
  L56-105 def agreement(judge: Sequence[int], human: Sequence[int], scale: Literal["binary", "ordinal"] = "binary", groups: Sequence[str | None] | None = None, alpha: float = 0.05) -> Agreement
src/judgeleague/trust/bias.py — Bias hints from stored data only: longer answers scored higher, judge of the app's vendor.
  L29-32 def vendor_family(model: str) -> str | None
  L41-66 def length_correlation(lengths: Sequence[float], scores: Sequence[float], labels: Sequence[float] | None = None) -> tuple[float, float] | None
  L69-89 def length_hint(lengths: Sequence[float], scores: Sequence[float], labels: Sequence[float] | None = None) -> tuple[bool, str | None]
  L92-104 def family_hint(judges: Iterable[str], models: Iterable[str]) -> tuple[bool, str | None]
src/judgeleague/trust/calibration.py — calibrate(): pick a judge on one half of the human labels and measure it on the other.
  L26-36 def split_cases(strata: Mapping[str, int], seed: int = 0) -> tuple[set[str], set[str]]
  L115-202 async def acalibrate(run: Run, labels: Mapping[str, int], judges: Mapping[str, Metric], *, pass_threshold: float | Mapping[str, float] | None = None, seed: int = 0, concurrency: int = 8, max_cost_usd: float | None = None, alpha: float = 0.05) -> CalibrationReport
  L266-282 def calibrate(run: Run, labels: Mapping[str, int], judges: Mapping[str, Metric], **options: Any) -> CalibrationReport
src/judgeleague/trust/collect.py — Scores of a run arranged by metric and case, and per-case pass rates.
  L25-37 class ScoredSample
    L33-37 def value(self) -> float | None
  L40-64 class ScoredCase
    L51-54 def slots(self) -> list[float | None]
    L56-59 def values(self) -> list[float]
    L61-64 def filled(self, value: float) -> list[float]
  L67-99 def collect_scores(run: Run) -> dict[str, dict[str, ScoredCase]]
  L102-110 def unmeasured(run: Run) -> dict[str, int]
  L113-120 def kinds_of(*runs: Run | None) -> dict[str, str]
  L123-129 def check_threshold(pass_threshold: float | Mapping[str, float] | None) -> None
  L132-147 def thresholds_for(names: Iterable[str], pass_threshold: float | Mapping[str, float] | None, kinds: Mapping[str, str]) -> dict[str, float]
  L150-153 def check_names(given: Iterable[str], known: Iterable[str], what: str) -> None
  L156-191 def pass_rates(run: Run, *, min_pass_rate: float | Mapping[str, float] = 1.0, pass_threshold: float | Mapping[str, float] | None = None) -> list[PassRate]
src/judgeleague/trust/correction.py — Correct a judge's mean score with human labels on a random subset of the cases.
  L25-37 class Correction
  L40-98 def corrected_bounds(judge_all: np.ndarray, judge: np.ndarray, human: np.ndarray, alpha: float = 0.05, tune: bool = True, codes_all: np.ndarray | None = None, codes: np.ndarray | None = None)
  L101-142 def corrected_mean(scores: Mapping[str, float], labelled: Mapping[str, tuple[float, float]], groups: Mapping[str, str | None] | None = None, alpha: float = 0.05, tune: bool = True) -> Correction
src/judgeleague/trust/dist.py — Student t, beta and binomial functions, so that runtime needs no scipy.
  L7-12 def bisect(below, low: float, high: float, steps: int = 80) -> float
  L15-35 def beta_cdf(x: float, a: float, b: float) -> float
  L42-44 def t_pvalue(t: float, df: int) -> float
  L47-52 def t_quantile(alpha: float, df: int) -> float
  L55-59 def binom_cdf(k: int, n: int, p: float) -> float
  L62-68 def beta_upper(k: int, n: int, confidence: float) -> float
  L71-77 def poisson_lower(k: int, alpha: float) -> float
src/judgeleague/trust/label_report.py — What human labels and stored outputs add to a trust report: agreement, correction, bias.
  L55-75 def add_bias(report: TrustReport, scored: list[ScoredCase], paired: dict, outputs: Mapping[str, str], judges: set[str], models: set[str]) -> None
  L78-100 def add_labels(report: TrustReport, scored: list[ScoredCase], labelled: tuple[str, list], cases: dict[str, ScoredCase], threshold: float, alpha: float) -> tuple[dict, str | None]
src/judgeleague/trust/labels.py — Human labels: checks, agreement with the judge, and the file a person fills in.
  L24-46 def check_labels(metric: str, given: Mapping[str, int], scale: str | None, owners: Mapping[str, str], cases) -> tuple[str, list[tuple[str, str | None, int]]]
  L49-53 def judged_value(case: ScoredCase, sample_id: str | None) -> float | None
  L56-58 def on_scale(value: float, scale: str, threshold: float) -> int
  L61-76 def agreement_over(scale: str, items: list, cases: Mapping[str, ScoredCase], threshold: float, alpha: float = 0.05) -> tuple[Agreement, int]
  L139-146 def sample_for_labeling(run: Run, n: int, seed: int = 0, metric: str | None = None) -> list[dict]
  L149-176 def draw_for_labeling(run: Run, n: int, seed: int = 0, metric: str | None = None, check: FileCheck | None = None) -> list[tuple[dict, list[LabelFile]]]
  L187-211 def write_labels_file(rows: Iterable[Mapping], path: str | Path, overwrite: bool = False, delimiter: str = ",") -> Path
  L214-271 def read_labels(path: str | Path, run: Run | None = None, encoding: str = "utf-8-sig") -> dict[str, int]
src/judgeleague/trust/paired.py — Paired comparison of two runs by case id, and Holm correction over metrics.
  L34-58 class Comparison
  L61-88 def paired_bounds(mean, deviations: np.ndarray, alpha: float)
  L91-104 def sign_flip_pvalue(sums: np.ndarray) -> float
  L107-109 def mcnemar_pvalue(gains: int, losses: int) -> float
  L112-127 def tango_bounds(gains: int, losses: int, n: int, q: float) -> tuple[float, float]
  L156-194 def compare_paired(baseline: Mapping[str, Sequence[float]], candidate: Mapping[str, Sequence[float]], groups: Mapping[str, str | None] | None = None, alpha: float = 0.05) -> Comparison
  L197-219 def holm(comparisons: Mapping[str, Comparison], alpha: float = 0.05) -> dict[str, Comparison]
src/judgeleague/trust/perturb.py — Test a metric: damage outputs it scored as good and count how often its score notices.
  L134-145 def estimate_check(run: Run, metrics: Iterable[Metric], *, perturbations: Sequence[str] | None = None, n: int = 30, seed: int = 0, pass_threshold: float | Mapping[str, float] | None = None) -> int
  L227-281 async def acheck_metric(run: Run, metrics: Iterable[Metric], *, perturbations: Sequence[str] | None = None, n: int = 30, seed: int = 0, max_cost_usd: float | None = None, pass_threshold: float | Mapping[str, float] | None = None, concurrency: int = 8, alpha: float = 0.05) -> list[MetricCheck]
  L284-323 def check_metric(run: Run, metrics: Iterable[Metric], *, perturbations: Sequence[str] | None = None, n: int = 30, seed: int = 0, max_cost_usd: float | None = None, pass_threshold: float | Mapping[str, float] | None = None, concurrency: int = 8) -> list[MetricCheck]
src/judgeleague/trust/perturb_data.py — What the metric test expects of each metric kind, and the words it damages outputs with.
src/judgeleague/trust/perturbations.py — Deterministic damage to a good output, and which metric kinds it must lower.
  L29-35 class Original
  L345-349 def damage(name: str, item: Original, others: Sequence[Original], index: int, metric: Any) -> Sample | None
src/judgeleague/trust/power.py — Sample size planner: how many cases for a target interval width or difference.
  L30-52 def n_for_half_width(half_width: float, mean: float = 0.5, std: float | None = None, ties: float = 0.0, alpha: float = 0.05) -> int
  L66-81 def mcnemar_power(n: int, mde: float, discordance: float, alpha: float = 0.05) -> float
  L84-129 def n_for_difference(mde: float, *, discordance: float | None = None, sd: float | None = None, ties: float = 0.0, largest: float = 1.0, power: float = 0.8, alpha: float = 0.05) -> int
  L132-143 def required_n(comparison: Comparison, mde: float, power: float = 0.8, alpha: float = 0.05) -> int
src/judgeleague/trust/report.py — Trust report per metric: what was measured, how uncertain it is, and the verdict.
  L240-324 def trust_report(run: Run, labels: Mapping[str, Mapping[str, int]] | None = None, critical: Iterable[str] = (), by: str | None = None, *, scales: Mapping[str, str] | None = None, pass_threshold: float | Mapping[str, float] | None = None, limits: Mapping[str, float] | None = None, alpha: float = 0.05, checks: Iterable[MetricCheck] = ()) -> list[TrustReport]
src/judgeleague/trust/stats.py — Intervals for one metric: mean, invalid-score range and critical violation bound.
  L25-35 class Interval
  L38-47 class InvalidRange
  L50-60 class CriticalBound
  L63-73 def case_means(cases: Sequence[Sequence[float]]) -> np.ndarray
  L76-84 def cluster_codes(groups: Sequence[str | None] | None, n: int) -> np.ndarray
  L87-90 def cluster_deviations(values: np.ndarray, codes: np.ndarray) -> np.ndarray
  L93-100 def tie_fraction(values: np.ndarray) -> np.ndarray
  L103-108 def score_bounds(mean, n_eff, q)
  L111-115 def mean_bounds(mean, deviations: np.ndarray, alpha: float)
  L118-127 def summary_bounds(mean, var, units: int, alpha: float, ties=0.0)
  L130-139 def wilson_bounds(successes: int, n: int, alpha: float) -> tuple[float, float]
  L142-163 def mean_interval(cases: Sequence[Sequence[float]], groups: Sequence[str | None] | None = None, alpha: float = 0.05) -> Interval
  L166-177 def invalid_range(cases: Sequence[Sequence[float | None]], groups: Sequence[str | None] | None = None, alpha: float = 0.05) -> InvalidRange
  L180-198 def critical_bound(cases: Sequence[Sequence[bool]], groups: Sequence[str | None] | None = None, confidence: float = 0.95) -> CriticalBound
src/judgeleague/video.py — video_frames(): still frames of a video as image attachments with their time, through PyAV.
  L29-34 def import_av(who: str) -> ModuleType
  L37-54 def open_video(av: ModuleType, path: Path) -> Iterator[tuple[Any, Any]]
  L57-70 def timed_frames(name: str, container: Any, stream: Any) -> Iterator[tuple[float, Any]]
  L73-81 def quarter_turns(frame: Any) -> int
  L84-88 def display_size(stream: Any, frame: Any) -> tuple[float, int]
  L200-238 def video_frames(path: str | Path, *, every: float = 1.0, max_frames: int = 60, max_size: int = 768, cache_dir: str | Path | None = None) -> list[Attachment]

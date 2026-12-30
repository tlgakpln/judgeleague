# Architecture & Code Map

> Agent-facing (English). Static layout and rules. Symbol-level map: `codemap.md` (auto-generated).
> This is the TARGET layout. What exists today is in `codemap.md`; modules land package by package.

## Layout
```
pyproject.toml            deps, entry point `judgeleague = judgeleague.cli:app`
scripts/codemap.py        regenerates context/codemap.md from module docstrings + public signatures (AST)
src/judgeleague/
  __init__.py             PUBLIC API: re-exports only (evaluate, trust, compare, TestCase, metrics...)
  pipeline.py             evaluate(): app -> runner -> metrics -> trust -> eval.lock -> store (the only orchestrator)
  execution.py            one run: store sample by sample, budget stop, resume, LockFile, run_sync
  scoring.py              score one sample, watch fatal judge errors, Ledger (cost), lock snapshot
  canary.py               fixed questions that reveal a silently changed judge model
  apps.py                 prompt_app(): prompt template + provider as an app
  config.py               judgeleague.yaml schema + loader -> Python API objects
  cli.py                  typer CLI: run | compare (0.1), audit (0.2), calibrate (0.3), view (1.0)
  cli_base.py             shared by the commands: typer app, errors -> exit codes, paths
  cli_tools.py            plan | clean
  cli_audit.py            audit: report on result files of other tools
  cli_calibrate.py        label | report | calibrate
  cli_check.py            check | rejudge
  cli_view.py             view
  rejudging.py            rejudge(): score stored outputs again without the app
  baseline.py             committable baseline file (scores + hashes), resolve_run(ref)
  store.py                SQLite persistence for Run/Sample/Score (.judgeleague/runs.db)
  core/
    types.py              ALL pydantic models: TestCase, Sample, Step, Attachment, Message, Score, Run, Completion, MetricResult
    report_types.py       pydantic models of the results: TrustReport, RunComparison, PassRate ...
    dataset.py            load/save datasets: jsonl, csv, yaml
    runner.py             generic async executor: calls the app per TestCase, concurrency limit, retries, k repeats (knows nothing about metrics)
    cache.py              disk cache keyed by hash(provider, model, prompt, params)
    lockfile.py           eval.lock write/read/diff; canary drift check
  providers/
    base.py               Provider protocol: complete(messages, **params) -> Completion; messages carry text + image/audio parts
    openai_compat.py      OpenAI-compatible HTTP (OpenAI, Gemini compat, Ollama, vLLM, OpenRouter)
    anthropic.py          Anthropic native HTTP
  video.py                video_frames(): frames of a video with their time (PyAV, optional extra)
  metrics/
    base.py               Metric protocol + registry (@register), MetricResult
    reference.py          non-LLM: exact, contains, regex, json_schema, similarity (embedding similarity = v2)
    rag.py                judge-based: faithfulness, context_precision, context_recall, answer_relevance
    judge.py              shared judge call: structured output, one repair, then invalid
    rubric.py             G-Eval style custom rubric metric
    safety.py             judge-based toxicity
    agent.py              tool_correctness (non-LLM), task_completion (judge)
    prompts/<lang>/*.yaml judge prompt templates; one file per metric; lang = en, tr
  trust/                  DIFFERENTIATOR — every Run passes through here
    stats.py              per-case intervals (Wilson for binary), kappa CI, paired comparison verdict
    power.py              sample size planner (MDE -> required n)
    collect.py            scores of a run grouped by metric and case; pass_rates()
    calibration.py        calibrate(): choose a judge on half of the labels, measure on the other (imports rejudging lazily)
    bias.py               length and same-family hints, no extra calls
    correction.py         corrected_mean(): score corrected with human labels
    labels.py             labelling file: sample, write, read
    label_report.py       the label part of a trust report
    perturb.py            check_metric(): damage good outputs, count what the metric notices
    perturbations.py      the damages; perturb_data.py: metric x damage table and texts
    report.py             assembles TrustReport + verdict
  comparison.py           compare(): paired comparison of two runs, latency and cost
  render.py               to_text(), to_json(); render_trust.py and render_base.py hold the parts
  synth/testset.py        basic synthetic test case generation from documents
  importers/
    files.py              csv/jsonl -> Run
    ragas.py deepeval.py  competitor result files -> Run (no competitor lib import)
    langfuse.py phoenix.py trace exports -> Run
  integrations/pytest_plugin.py   assert_eval + significance-based failure
  html_report.py          to_html(), save_html(): one file, no server; parts in report_assets/
tests/                    mirrors src/judgeleague/ 1:1 (src/judgeleague/trust/stats.py -> tests/trust/test_stats.py)
tests/fixtures/           small sample datasets, recorded provider responses (no live API in tests)
examples/                 runnable demos; examples/quickstart/ is the README demo
docs/                     user docs (English)
```

## Dependency rules (enforced by review; keep imports one-directional)
- `core/` imports nothing outside `core/`. `core/types.py` imports nothing internal except re-exports of `core/report_types.py`.
- `store.py`, `importers/` -> core only.
- `providers/` -> core. `video.py` -> core, providers. `metrics/` -> core, providers, video. `synth/` -> core, providers, metrics, execution.
- `trust/stats.py`, `power.py`, `report.py` -> core only (pure numpy).
- `trust/calibration.py`, `bias.py`, `perturb.py` -> core, providers, metrics (they re-run judges).
- `comparison.py`, `render.py` -> core, trust. `pipeline.py` -> everything above.
- Consumers (nothing below them imports them): `cli.py`, `config.py`, `integrations/`, `html_report.py`. The other pages (`serve_page.py`, `label_page.py`) may use the helpers of `html_report.py`.
- Competitor libraries are never imported.

## Contracts
- **Scope**: the core knows only scenario -> steps/output -> score -> trust. It must not import or mention a domain (RAG, agent, vision, robot); domains are metric packs under `metrics/`.
- **App** (system under test): any callable `(TestCase) -> str | dict`, sync or async. Dict keys: `output` (required), `retrieved_contexts`, `steps`, `tool_calls` (converted to `steps`), `metadata`. YAML refers to it as `"module.path:function"` (HTTP endpoint = v2).
- **Multimodal**: `Attachment(kind: image|audio|video|document|data, uri, mime, sha256)` on TestCase/Sample. `Message.content` is `str | list[Part]` (text/image/audio parts). Providers map parts to their API; an unsupported part raises a clear error. v1 carries attachments; VLM metrics v2 (`metrics/vision.py`), audio v3 (`metrics/audio.py`). Cache/lock hash attachments by sha256, never by bytes.
- **Score**: unique per (sample, metric, repeat). `value: float | None` in [0,1] + `status: "ok" | "invalid"`. Judge parse failure → invalid, never NaN; reports count invalids separately.
- **Critical metrics**: never averaged away. Report violations and the upper bound of the true rate; one violation fails the run; zero violations is never worded as "safe".
- **Human labels**: per metric either binary (pass/fail) or ordinal 1–5. Judge scores are binned to the same scale; binary → Cohen's kappa, ordinal → quadratic weighted kappa.
- **Statistics**: the unit is the test case; repeats are averaged inside it, never treated as independent rows. Comparisons pair by case id. If `TestCase.group` is set, cluster by group. A zero-width interval is a bug. Evidence: `audit.md` I1-I10.
- **Thresholds** (defaults in `trust/report.py`, overridable in YAML), applied to the LOWER bound of the kappa interval: >= 0.6 reliable, 0.4-0.6 suspect, < 0.4 unreliable; CI half-width > 0.1 -> suspect. A judge metric without human labels is at best `unverified`, never `reliable`.
- **Judge input**: the evaluated output is untrusted data; delimit it in the prompt and never place it in the system message.
- **audit**: imported runs get stats only (CI, n, power, compare). `--rejudge` re-scores via `pipeline.py` with our metrics. Uncomputable fields show "not measured", never guessed.
- **Versioning**: 0.x semver; public API removal only after one minor release with a DeprecationWarning.

## Where to change X
| Task | File(s) |
|---|---|
| Add a metric | `metrics/<family>.py` + `metrics/prompts/en/<name>.yaml` (+ `tr/`) + test |
| Audit a new kind of system | new pack `metrics/<domain>.py`; core stays unchanged |
| Add an LLM provider | `providers/<name>.py` implementing `providers/base.py` |
| Add a judge language | `metrics/prompts/<lang>/` + validation record in `trust/calibration.py` data |
| Change a statistic / CI method | `trust/stats.py` |
| Change report fields / verdict | `trust/report.py` + `core/report_types.py` if model changes |
| Add an import format | `importers/<name>.py` + register in `cli.py audit` |
| Add a CLI command | `cli.py` |
| Change YAML config | `config.py` |
| Change stored schema | `store.py` + migration note in `CHANGELOG.md` |

## Conventions that keep reads cheap
- Every module starts with a ONE-line docstring: it feeds `codemap.md`.
- Max ~300 lines per file; split before exceeding.
- Public names have no leading underscore and appear in `codemap.md`; helpers are `_private`.
- Data models live only in `core/types.py` and `core/report_types.py` (YAML validation models stay private in `config.py`); no duplicate dataclasses elsewhere.
- `codemap.md` format (deterministic, sorted by path): `path — docstring` line, then `  L<start>-<end> class|def name(signature)` per public symbol. Line numbers let agents read exact ranges.
- Tests never hit live APIs: use `tests/fixtures/` recorded responses.

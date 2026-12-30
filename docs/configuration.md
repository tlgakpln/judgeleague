# Configuration reference

`judgeleague run` reads `judgeleague.yaml` from the current folder, or the file you name.
Paths are relative to that file. Unknown and repeated keys are errors.

> **Only run configuration files you trust.** `app: module:function` imports that module from
> the file's folder and runs it. That is arbitrary Python code with your permissions.

## Example

```yaml
dataset: dataset.jsonl
app: shop_bot:answer

providers:
  local:
    id: ollama:gemma3:4b             # runs on this machine, needs no key
  cloud:
    id: anthropic:claude-haiku-5-5   # reads ANTHROPIC_API_KEY

metrics:
  - kind: contains
    name: fact
    min_pass_rate: 0.5
  - kind: correctness
    provider: local
  - kind: rubric
    name: no_refund_promise
    provider: cloud
    criteria: The answer does not promise a refund or a discount that the question did not ask about.
    critical: true
repeats: 2
```

## Top-level keys

| Key | Default | Meaning |
|---|---|---|
| `dataset` | required | A `.jsonl`, `.csv`, `.yaml` or `.yml` file, or a mapping (below). |
| `app` | required | The system under test (below). |
| `metrics` | required | A list; at least one. Names must be unique. |
| `providers` | none | Named models, used by `app` and by metrics. |
| `repeats` | 1 | App runs per test case. |
| `concurrency` | 8 | Samples in progress at once. |
| `timeout` | none | Seconds for one app call. |
| `max_cost_usd` | none | Stop when spending reaches this. Every judge needs a `price`. |

## dataset

```yaml
dataset:
  path: questions.csv
  encoding: cp1254          # default utf-8-sig
  columns: {soru: input, cevap: expected}
```

Fields of a test case: `id`, `input`, `expected` (a text or a list of acceptable texts),
`group`, `contexts`, `expected_tools`, `attachments`, `metadata`. Common column names such as
`question` or `ground_truth` are recognised. Other columns go to `metadata`. A missing `id` is
derived from the content. Cases with the same `group` are treated as dependent.

## app

```yaml
app: my_module:my_function
```

The function receives a `TestCase` and returns a string, or a dict with `output` and optionally
`retrieved_contexts`, `steps`, `tool_calls`, `metadata`. It may be `async`.

To test a prompt without writing code:

```yaml
app:
  provider: local           # a name under providers, or "kind:model"
  system: You are the support bot of a small shop.
  prompt: "Answer the customer in one sentence: {input}"
```

`{input}` and `{contexts}` are filled from the test case.

## providers

`id` is `kind:model`. Kinds: `openai`, `anthropic`, `gemini`, `ollama`, `openrouter`, `vllm`.

| Key | Meaning |
|---|---|
| `base_url` | Another server that speaks the same API. |
| `api_key_env` | **Name** of the environment variable that holds the key. |
| `price` | `[input, output]` in USD per million tokens. Needed for cost figures and limits. |
| `cache` | Reuse stored answers. Default: on for judges, off for the app. |
| `timeout`, `max_retries`, `max_concurrency` | Per provider. |
| `requests_per_minute` | Spread the calls to stay below a quota, for example `15` for a free Gemini key. |

API keys cannot be written in this file; a key such as `api_key` is refused. With a custom
`base_url` on another host, the default key variable is not read, so set `api_key_env`.

`max_cost_usd` also needs a price for local judges. Write `price: [0, 0]` for them.

## metrics

A metric is a kind name (`- exact`) or a mapping. Common keys:

| Key | Meaning |
|---|---|
| `kind` | See below. |
| `name` | Name in reports; default is the kind. |
| `provider` | Judge model, for judge metrics. |
| `critical` | One violation fails the run. It is reported separately, never averaged away. |
| `threshold` | Score needed to pass, 0 to 1. Default 0.5; 1 for `faithfulness`, `image_faithfulness`, `audio_faithfulness`, `image_text`, `speech_accuracy` and `requirements` ([why](metrics.md#faithfulness)). It follows the `kind`, not the `name`. |
| `min_pass_rate` | Share of repeats each case must pass, 0 to 1. |

There are no metric weights and no combined score, on purpose.

| Kind | Options | Model needed |
|---|---|---|
| `exact` | `ignore_case`, `ignore_whitespace` | no |
| `contains` | `texts` (default: `expected`), `mode: all` or `any`, `ignore_case` | no |
| `regex` | `pattern`, `full_match`, `ignore_case` | no |
| `json_schema` | `schema`, `allow_fence` | no |
| `similarity` | `ignore_case`, `ignore_whitespace`, `max_length` (edit distance, not meaning) | no |
| `word_accuracy` | none (1 - word error rate, for transcripts) | no |
| `requirements` | `source` (`files` or `text`, required), `lang`, `judge_params`; reads the column `questions` | yes |
| `character_accuracy` | none (1 - character error rate, for Japanese, Chinese or Thai) | no |
| `speech_accuracy` | `unit` (`word` or `character`), `lang`, `judge_params` (words spoken in a generated recording, against `expected`) | yes |
| `image_text` | `lang`, `judge_params` (text drawn in a generated image, against `expected`) | yes |
| `image_size` | `min_width`, `min_height`, `aspect_ratio` (quoted, such as `"16:9"`), `tolerance`; at least one of the first three | no |
| `audio_quality` | `max_silence`, `max_clipping`, `min_duration`, `max_duration`, `silence_db`; at least one limit (PCM WAV) | no |
| `video_format` | `min_` and `max_` of `duration`, `width`, `height`, `frame_rate`; `sound` (`true` or `false`); all optional. Needs the `video` extra | no |
| `tool_correctness` | `check_arguments`, `ordered`, `allow_extra` | no |
| `step_efficiency` | `ignore` (tools whose repeats are fine) | no |
| `correctness` | `lang`, `judge_params` | yes |
| `rubric` | `criteria`, `scale: binary` or `1-5`, `examples`, `include_steps`, `lang`, `judge_params` | yes |

`regex` and the `pattern` keywords of `json_schema` stop after 1 second and give an invalid
score. A schema that combines `patternProperties` with `unevaluatedProperties` is refused.

The judge prompts are in English. How well a judge handles other languages is not measured.
RAG, agent and safety kinds (`faithfulness`, `toxicity` and others): [metrics.md](metrics.md).

## Custom metrics

Define it in the module that holds your app (or one it imports). The YAML file can then name it.

```python
from judgeleague import metric


@metric
def short_answer(case, sample):
    """The answer fits in 80 characters."""
    return len(sample.output) <= 80
```

```yaml
metrics:
  - short_answer
```

Return a bool, a number from 0 to 1, or a `MetricResult`. Test your metric with answers that
should pass and answers that should fail.

## Files next to the configuration

| File | Commit it? | Content |
|---|---|---|
| `eval.lock` | yes | Dataset hash, metric options (rubric criteria and examples included), judge models and addresses, prompt hashes. |
| `judgeleague.baseline.json` | yes | Scores, case ids, input hashes and a copy of the lock. No inputs or outputs. |
| `.judgeleague/` | no | Stored runs (inputs, outputs, scores, reasons) and cached judge answers. It writes its own `.gitignore`. |

Do not put secrets in criteria, examples or case ids.

`eval.lock` is written by the first run. Later runs warn when they differ from it;
`--update-lock` rewrites it. `--canary` asks each judge a few fixed questions to notice a
silently changed model. Use it from the first run, or once with `--update-lock`, so that there
is something to compare with.

## Synthetic test sets from documents

```console
$ judgeleague synth handbook.md faq.txt --provider ollama:gemma4:e4b --n 20 --out testset.jsonl
```

A model writes one question, its answer and a supporting quote for each drawn passage of the
`.txt` and `.md` documents (no PDF or web pages). The number of planned calls is printed first.

| Option | Meaning |
|---|---|
| `--provider` | `kind:model`, or a name under `providers` in `--config` (default `judgeleague.yaml`). |
| `--n`, `--seed`, `--chunk-size` | Test cases wanted (20), which passages are drawn, characters per passage (1500). |
| `--lang` | Language of the prompts and questions; `en` is built in. |
| `--out` | New `.jsonl`, `.csv` or `.yaml` file, default `testset.jsonl`; never overwritten. |
| `--no-verify` | Skip the second answer and its comparison (two calls per question). |
| `--max-cost` | Stop at this cost in USD; what was made is written and the exit code is 3. |

At most one question comes from a passage. A pair is dropped when the quote is not in the passage
(white space aside), the question only makes sense with the document ("in the text above"), the
answer is empty, the question shares 80% or more of its words with an earlier one (shared words
divided by all words of the two), or, unless `--no-verify`, a second answer from the passage alone
does not agree. The command says how many were dropped and why, and never fills the gap.

Each case has the passage in `contexts`, the document as `group` (statistics then treat questions
of one document as related) and, in `metadata`, the source, quote, model, prompt version and
`synthetic: true`.

Before you use a set:

- Synthetic questions are easier and more uniform than real user questions. Read them.
- Your documents are sent to the provider you choose; a local model keeps them on your machine.
- Do not judge answers with the model that wrote the questions unless human labels back the judge.

In Python: `generate_testset(["handbook.md"], "ollama:gemma4:e4b", n=20)`; then
`save_dataset(cases, "testset.jsonl")`.

### Drafting the questions of `requirements`

```console
$ judgeleague questions prompts.jsonl --provider gemini:<model> --out dataset.jsonl
```

A model reads the `input` of each test case (not its attachments or `expected`) and drafts the
yes/no `questions` of the [`requirements`](metrics.md#requirements) metric into a new file. Read
and correct them before you use it. An evaluation never writes questions itself: two versions of
your app must sit the same exam.

The `attachments` of a case are not sent. For an input such as "edit this picture" the model
writes without seeing the picture: the command names those cases before the calls, and their
drafts need a closer look.

| Option | Meaning |
|---|---|
| `--provider`, `--config`, `--lang`, `--max-cost` | As for `synth`. |
| `--out` | New `.jsonl` file; never overwritten. |
| `--max-questions` | Most questions per test case (6, at most 30). |

One call per case, plus one repair for an unusable reply. A case that has `questions` is kept
without a call. A case with no usable reply is written without questions and named. At the cost
limit the rest are written without questions and the exit code is 3; run the command again on
that file, with a new `--out`, to draft only those. Every case gets an `id`, its other fields are
kept, and the questions are written under `metadata`.

A provider error (a rate limit, the network) also stops the drafting: the file is written with
what there is, the error is named and the exit code is 3. If the very first call fails and no
case had questions, no file is written and the exit code is 2. `questions` that are absent,
blank or `[]` count as none and are drafted. Anything else that `requirements` cannot read stops
the command before the first call, naming the case, so that nobody's work is overwritten.

In Python: `draft_questions(load_dataset("prompts.jsonl"), "gemini:<model>")`, then
`save_dataset(cases, "dataset.jsonl")`.

## Audit: results of any tool

`judgeleague audit FILE` prints the trust report of scores that already exist. FILE is CSV, JSONL
or a JSON list with one row per app run; Ragas tables, DeepEval test run files
(`test_run_*.json`) and [Langfuse and Phoenix traces](#recorded-traces-langfuse-and-phoenix) are
recognised. No library of those tools is imported.

| Option | Meaning |
|---|---|
| `--score COL` | Score column, repeatable. Default: numeric columns within 0-1. |
| `--label METRIC=COL` | Human labels of a metric: 0/1, true/false, pass/fail, yes/no or 1-5. |
| `--column COL=FIELD` | Name a column: id, input, output, expected, contexts, group, ... |
| `--judge NAME`, `--no-judge` | Who scored. Default: an unchecked judge called `unknown`. |
| `--scale LOW:HIGH` | Scale of the scores, mapped onto 0-1. |
| `--format`, `--encoding` | Override the recognised format or the UTF-8 encoding. |
| `--by KEY`, `--critical METRIC` | As in a run; other columns are case metadata. |
| `--compare-to FILE` | Older results; cases are paired by id, else by input and expected. |
| `--rejudge` | Score the stored outputs again with the metrics of `--config`; the app is not called. |
| `--save`, `--json` | Store as a run (without the labels); machine-readable output. |

Exit codes are those of `run`. An empty cell or text in a score column is an invalid score, not
0. Repeated ids are repeats of one case and must have the same input. The file is only read:
nothing in it is executed.

The id of a case is the `id` column (or the one named with `--column COL=id`), else it is made
from `input` and `expected`; a `case_id` column is the id only when the file has neither `id` nor
`input`. With none of these, cases are numbered by row, and a comparison warns that the same
results in another order would give wrong changes.

In Python: `run, labels = load_results("results.csv", labels={"correctness": "human"})`, then
`trust_report(run, labels)`; `rejudge(run, [Faithfulness("openai:...")])` scores again.

### Recorded traces: Langfuse and Phoenix

Only files are read: nothing connects to either service. Export them with their own clients.

Phoenix (tested with `arize-phoenix` 23.3.0, client 5.1.1). Annotations go into the same JSON
lines file, after the spans:

```python
spans = client.spans.get_spans_dataframe(project_identifier="my-app", limit=10_000)
spans.to_json("traces.jsonl", orient="records", lines=True, date_format="iso")
notes = client.spans.get_span_annotations_dataframe(spans_dataframe=spans, project_identifier="my-app")
notes.reset_index().to_json("traces.jsonl", orient="records", lines=True, mode="a")
```

A CSV of the spans dataframe and the JSON of `client.spans.get_spans()` are read too.

Langfuse (tested with the response models of `langfuse` 5.3.0, not against a server): the pages of
the observations API and the scores API, one JSON response per line. Follow `meta.cursor` to get
every page.

```python
observations = langfuse.api.observations.get_many(fields="core,basic,io,usage,metadata")
scores = langfuse.api.scores.get_many(fields="subject")
with open("traces.jsonl", "w", encoding="utf-8") as file:
    file.write(observations.json() + "\n" + scores.json() + "\n")
```

Files exported from the Langfuse web interface and the older traces API are not supported.

| Recorded | Becomes |
|---|---|
| One trace | One sample; input and output of the root span. Traces with equal input are repeats of one case. |
| Retriever spans | Retrieved contexts. In Langfuse the output must be texts, or objects with `page_content`, `content` or `text`. |
| Tool spans | Steps with arguments and result, in time order. |
| Root span time, model costs | `latency_ms`, `cost_usd`. |
| Root span error | The sample's error. |
| Human annotations (Langfuse `ANNOTATION`) | Human labels of the metric of the same name. |
| LLM annotations (Langfuse `EVAL`) | Scores of a judge. |
| Code annotations | Scores without a judge. |
| Langfuse scores sent through the API | Scores of an unknown judge, since their maker is not recorded. |

What is missing or cannot be read is listed in the notes. Text scores are not read.

Partly scored traffic is normal. A trace that a metric never scored is not a failed measurement:
the metric is computed on the scored traces, and the report says so ("scored on 2 of 3 traces;
the interval speaks only for the scored ones"). The scored traces may not be a random sample of
the rest. A score that exists but cannot be used is invalid, and over 10% invalid scores end
with exit code 3. In `compare`, only traces scored in both files are paired. To score recorded traffic with these metrics, use `--rejudge`; human annotations named like
one of them then check it. After `--rejudge`, a trace without a score counts as invalid again.

## Human labels

| Command | Meaning |
|---|---|
| `judgeleague label RUN --n 50 --out labels.csv` | Draw random outputs into a CSV with an empty `label` column; judge scores are not shown. `--metric`, `--seed`, `--delimiter ";"`. |
| `judgeleague report RUN [--labels labels.csv]` | Trust report of a stored run, with the corrected score if labelled. `--metric` names the metric if the run has several; `--json`. |
| `judgeleague calibrate RUN --labels labels.csv` | Compare the judge metrics of `--config` on the labelled outputs. `--metric` (repeatable), `--seed`, `--max-cost`, `--json`. |

Labels are 0/1, true/false, pass/fail, yes/no or 1-5. Keep the `id` column as it is (a spreadsheet
may turn an id such as `001` into a number). Save as CSV UTF-8; `;` as delimiter is fine (many
spreadsheets need it: `label --delimiter ";"`). Cells
that a spreadsheet would run as a formula start with an added `'`. How the numbers are computed:
[statistics.md](statistics.md#corrected-score).

If cases or outputs have files, the CSV gets a `files` column and `label` also writes a page next
to it (`labels.html`) that shows the images and plays the recordings; the labels still go into the
CSV. The page points to files on this computer, so if you send it to someone else, send the files
too. Both name the files by their full path, which can hold your user name.

## Score again and test the metrics

| Command | Meaning |
|---|---|
| `judgeleague rejudge RUN` | Score the stored outputs of RUN with the metrics of `--config`, store a new run and print its report. Sample ids are kept, so labels still apply. `--metric` (repeatable), `--max-cost`, `--json`. |
| `judgeleague check RUN` | Do these metrics notice injected errors? See [metrics.md](metrics.md#testing-a-metric). `--metric`, `--perturbation` (repeatable), `--n` (30), `--seed`, `--max-cost`, `--json`. |

`check` exits with 1 when a kind of damage is proven to be caught too rarely, and with 3 when a
metric could not be measured (no good output, no fitting damage, cost limit, over 10% invalid).

## HTML report

`judgeleague view RUN` writes one HTML file about a stored run and opens it when used on a
terminal. The file needs no server and loads nothing from the network.

| Option | Meaning |
|---|---|
| `--compare-to REF` | Run or baseline file to compare with. A baseline file holds no outputs, so "before" shows scores only. |
| `--labels FILE`, `--metric` | Human labels, as in `report`. |
| `--out FILE` | Default `.judgeleague/report-<run id>.html` next to the configuration. |
| `--no-outputs` | Leave out inputs, outputs, contexts, steps, metadata and score reasons, to share the file. Case ids, metric names and numbers stay. |
| `--open` / `--no-open` | Open the browser; default only on a terminal. |

`run` and `compare` take `--html FILE` for the same report. Attachments are listed by name and
type; their content is not embedded. In Python: `to_html(run, ...)` and `save_html(run, path, ...)`.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Fine. An inconclusive comparison is fine too, and says so. |
| 1 | Proven regression, critical violation or minimum pass rate missed. |
| 2 | Usage or configuration error. |
| 3 | No answer: the run stopped unfinished (cost limit or interrupt), over 10% of the scores are invalid, or nothing could be compared. |

`run --save-baseline` writes nothing, and leaves an older file as it is, when a metric could not be
measured, when nothing could be compared with `--compare-to`, when a compared metric was not measured
there, or when the run is worse than it. To replace a baseline on purpose after you changed the cases
or metrics, leave out `--compare-to`.

The 10% rule holds for both sides of a comparison: the run and what it is compared with.
`pytest --judgeleague-update-baseline` is not for CI: it rewrites the baseline files and compares
nothing.

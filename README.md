<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tlgakpln/judgeleague/main/docs/assets/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/tlgakpln/judgeleague/main/docs/assets/logo-light.svg" alt="JudgeLeague" width="460">
  </picture>
</h1>

<p align="center">
  <b>Did your AI app really break, or was it chance?</b><br>
  Evaluate LLM apps in Python, and see how far each score can be trusted.
</p>

<p align="center">
  <a href="https://pypi.org/project/judgeleague/"><img src="https://img.shields.io/pypi/v/judgeleague?color=5a4387" alt="PyPI version"></a>
  <a href="https://pypi.org/project/judgeleague/"><img src="https://img.shields.io/pypi/pyversions/judgeleague?color=5a4387" alt="Python versions"></a>
  <a href="https://github.com/tlgakpln/judgeleague/actions/workflows/ci.yml"><img src="https://github.com/tlgakpln/judgeleague/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status"></a>
  <a href="https://github.com/tlgakpln/judgeleague/blob/main/LICENSE"><img src="https://img.shields.io/github/license/tlgakpln/judgeleague?color=5a4387" alt="License"></a>
</p>

<p align="center">
  <a href="https://github.com/tlgakpln/judgeleague/blob/main/docs/index.md">Documentation</a> ·
  <a href="https://github.com/tlgakpln/judgeleague/blob/main/docs/quickstart.md">Quickstart</a> ·
  <a href="https://github.com/tlgakpln/judgeleague/tree/main/examples">Examples</a> ·
  <a href="https://github.com/tlgakpln/judgeleague/blob/main/CHANGELOG.md">Changelog</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tlgakpln/judgeleague/main/docs/assets/flow-dark.svg">
    <img src="https://raw.githubusercontent.com/tlgakpln/judgeleague/main/docs/assets/flow-light.svg" alt="Three examples. A change that makes 14 of 30 cases worse: BROKE. A change that makes 2 worse and 1 better: NOT PROVEN, it could be chance. An AI judge that says 0.94 where people say 0.70: UNRELIABLE." width="100%">
  </picture>
</p>

The first example in the terminal:

```console
$ judgeleague compare judgeleague.baseline.json last
BROKE: fact got worse by 0.47; chance does not explain it.

metric                  before  after   change   interval          n      verdict
fact                    0.93    0.47    -0.47    -0.65 .. -0.29    30     WORSE
Interval confidence 95% (Holm correction over the metrics).

fact: 14 case(s) worse, 0 better, 16 unchanged
  worse: q12 (1/1 -> 0/1), q13 (1/1 -> 0/1), q14 (1/1 -> 0/1), q15 (1/1 -> 0/1), q16 (1/1 -> 0/1),
    q17 (1/1 -> 0/1), q18 (1/1 -> 0/1), q19 (1/1 -> 0/1) and 6 more

latency (ms): not measured
cost (USD): not measured
```

This is the [quickstart](https://github.com/tlgakpln/judgeleague/tree/main/examples/quickstart/) after a change that cuts every answer to its first
sentence. The command exits with code 1, so CI fails.

## Install

Python 3.11 or newer.

```bash
pip install judgeleague
```

The examples are in the repository:

```bash
git clone https://github.com/tlgakpln/judgeleague
cd judgeleague
```

## Quickstart (no API key)

The example app is a support bot with canned answers. The data is synthetic and nothing leaves
your machine. Step by step: [docs/quickstart.md](https://github.com/tlgakpln/judgeleague/blob/main/docs/quickstart.md).

```bash
cd examples/quickstart
judgeleague run --save-baseline                              # measure today's app
BOT_CHANGE=concise judgeleague run --compare-to judgeleague.baseline.json    # exit code 1
BOT_CHANGE=friendly judgeleague run --compare-to judgeleague.baseline.json   # exit code 0
```

In PowerShell, set the variable first: `$env:BOT_CHANGE = "concise"`, and remove it afterwards
with `Remove-Item Env:BOT_CHANGE`.

The second change breaks two answers and fixes one. That is too little to tell from chance, and
the output says so:

```console
NOT PROVEN: 2 case(s) got worse, but this could be chance.
'No difference found' does not mean the runs are the same.

metric                  before  after   change   interval          n      verdict
fact                    0.93    0.90    -0.03    -0.20 .. +0.12    30     inconclusive
Interval confidence 95% (Holm correction over the metrics).

fact: 2 case(s) worse, 1 better, 27 unchanged
  worse: q01 (1/1 -> 0/1), q02 (1/1 -> 0/1)
  better: q29 (0/1 -> 1/1)
  no difference found; cases needed to detect 0.10: about 78 (have 30)
```

## Examples: text, images and sound

Three small examples in [examples/multimodal](https://github.com/tlgakpln/judgeleague/tree/main/examples/multimodal). The answers under test are written by hand,
some of them wrong on purpose, so that you can see what the judge catches. The verdicts below are
what `gemini-3.5-flash-lite` returned in December 2026. They need `GEMINI_API_KEY`.

```bash
cd examples/multimodal
judgeleague run text.yaml
judgeleague run image.yaml
judgeleague run audio.yaml
judgeleague run transcribe.yaml
judgeleague serve --config text.yaml    # read every verdict and its reason
```

### Text: is the answer supported by what was retrieved?

```yaml
metrics:
  - kind: faithfulness
    provider: judge
```

Retrieved: *"Returns are accepted for 14 days after delivery. The customer pays return shipping."*
and *"Our shop was founded in 2015 in Izmir."*

| Answer under test | Score | The judge's reason |
|---|---|---|
| You have 14 days after delivery to return it. | 1.0 | supported |
| The shop pays for return shipping. | **0.0** | not supported: the shop pays |
| It was founded in 2015 in Izmir. | 1.0 | 2 of 2 supported |
| It was founded in 2015. It has 200 employees. | **0.5** | not supported: 200 employees |

### Images: does a vision model describe what is there?

<img src="https://raw.githubusercontent.com/tlgakpln/judgeleague/main/examples/multimodal/chart.png" alt="Bar chart: a short red bar, a tall blue bar and a middle green bar" width="360">

```yaml
# image.yaml
metrics:
  - kind: image_faithfulness
    provider: judge           # a model that can see

# image.dataset.yaml
- id: tallest
  input: Which bar is the tallest?
  attachments: [{kind: image, uri: chart.png, mime: image/png}]
```

| Answer under test | Score |
|---|---|
| The blue bar is the tallest. | 1.0 |
| The chart has five bars. | **0.0** |
| The green bar is taller than the red bar. | 1.0 |
| There are three bars. The red one is the tallest. | **0.5** |

### Sound: did it hear right?

The judge listens to the attached recording (wav or mp3) and checks every statement against it.

```yaml
# audio.yaml
metrics:
  - kind: audio_faithfulness
    provider: judge           # a model that can listen

# audio.dataset.yaml
- id: cancel-ok
  input: What does the caller want?
  attachments: [{kind: audio, uri: cancel.wav, mime: audio/wav}]
```

| Recording says | Answer under test | Score |
|---|---|---|
| [cancel my order 512](https://github.com/tlgakpln/judgeleague/blob/main/examples/multimodal/cancel.wav) | The caller wants to cancel order 512. | 1.0 |
| the same | The caller wants to track order 215. | **0.0** |
| [change my address to 9 Oak Street](https://github.com/tlgakpln/judgeleague/blob/main/examples/multimodal/address.wav) | The caller wants a new delivery address: 9 Oak Street. | 1.0 |
| the same | The caller asks for a refund. | **0.0** |

### Test a model that sees or hears

Make the model the `app`. It gets the images and recordings of each case, and `word_accuracy`
(1 - word error rate) compares its transcript with yours, without a judge:

```yaml
# transcribe.yaml
app:
  provider: listener
  prompt: "{input}"
providers:
  listener:
    id: gemini:gemini-3.5-flash-lite
    requests_per_minute: 15   # stay below a free quota
metrics: [word_accuracy]
```

The model wrote down both recordings without a word error. These examples are tiny and easy (simple shapes, clear synthetic speech): they show
how it works, not how accurate the judge is. Video and image generation are not covered.

## What each score comes with

`judgeleague run` prints, for every metric:

```console
metric                  verdict     mean          95% interval    n      invalid  kappa (low)
fact                    suspect     0.90          0.74 .. 0.97    30     0        no judge
```

- A mean with a 95% interval, computed over test cases, not over repeats.
- `n`, and the number of scores that could not be measured (`invalid` is not the same as 0).
- Judge agreement with human labels (kappa), or a plain statement that it was not measured.
- A verdict with its reasons. `suspect` here means 30 cases give an interval too wide to rely on.
- For `critical` metrics: the violations, and how high the true rate may still be.

## In pytest

```python
from shop_bot import answer

from judgeleague import Contains


def test_shop_bot(assert_eval):
    assert_eval(
        "dataset.jsonl",
        answer,
        [Contains(name="fact")],
        baseline="judgeleague.baseline.json",
    )
```

The test fails on a proven regression against the baseline, a violation of a `critical` metric, a
case under `min_pass_rate`, or more than 10% invalid scores. An inconclusive change is a warning.
Create or renew the baseline with `pytest --judgeleague-update-baseline`, and commit it.

## Results you already have

`judgeleague audit` reads scores that another tool made (CSV, JSONL, Ragas, DeepEval, Langfuse or
Phoenix files) and says how far they can be trusted. With a column of human labels it also checks
the judge. This is the [synthetic example](https://github.com/tlgakpln/judgeleague/tree/main/examples/audit/), an over-generous judge:

```console
$ judgeleague audit results.csv --label correctness=human
...
metric                  verdict     mean          95% interval    n      invalid  kappa (low)
correctness             unreliable  0.94          0.87 .. 0.97    100    0        0.26 (0.08)

correctness: unreliable
  - kappa 0.26, lower bound 0.08 on 100 labels (below 0.40)
  - judge catches passes (TPR) 1.00 [0.95 .. 1.00], fails (TNR) 0.20 [0.09 .. 0.38]
```

`--compare-to` pairs two files case by case, and `--rejudge` scores the stored outputs again with
your metrics without calling the app. Moving from Ragas, DeepEval or Promptfoo:
[docs/migrating.md](https://github.com/tlgakpln/judgeleague/blob/main/docs/migrating.md).

## Your own app

A dataset (`.jsonl`, `.csv` or `.yaml`), one test case per line:

```json
{"id": "q01", "input": "How long do I have to return an item?", "expected": "30 days"}
```

and a `judgeleague.yaml` next to it:

```yaml
dataset: dataset.jsonl
app: my_app:answer        # answer(case) returns a string; case.input is the question
metrics:
  - kind: contains        # the answer must contain the expected text
    name: fact
repeats: 3                # run the app 3 times per case
```

Then `judgeleague run`. **The configuration runs the code it names, so use only files you
trust.**

For a judge, name a model. Local and cloud models work:

```yaml
dataset: dataset.jsonl
app: my_app:answer
providers:
  local:
    id: ollama:gemma3:4b             # needs Ollama running and the model pulled
  cloud:
    id: anthropic:claude-haiku-5-5   # reads ANTHROPIC_API_KEY; costs money
metrics:
  - kind: correctness
    provider: local
  - kind: rubric
    name: no_refund_promise
    provider: cloud
    criteria: The answer does not promise a refund or a discount that the question did not ask about.
    critical: true
```

Also: `openai`, `gemini`, `openrouter`, `vllm`, and any server with a compatible API. Until you
give human labels, a judge metric is reported as `unverified`, never as `reliable`.

API keys come from environment variables, such as `GEMINI_API_KEY`; `.env` files are not read.
The built-in judge prompts were tried on two Gemini models in December 2026, with 15 hand-made
cases: `gemini-3.5-flash-lite` judged all 15 as expected, `gemini-3.1-flash-lite` 13 (one wrong
judgement, one rate-limit error). `step_relevance` and `knowledge_retention` were tried on ten more
cases, all judged as expected by `gemini-3.5-flash-lite`. This shows that the calls work; it does not measure how
accurate a judge is.

## More commands

| Command | Answers |
|---|---|
| `judgeleague view last` | One HTML file with every case. `--no-outputs` leaves your texts out. |
| `judgeleague serve` | The verdict on your newest run, all runs and every case in your browser. This machine only. |
| `judgeleague label last` | A file for you to label outputs; `report --labels` then corrects the score. |
| `judgeleague calibrate last --labels labels.csv` | Which judge agrees best with you? |
| `judgeleague check last` | Do the metrics notice damaged outputs? |
| `judgeleague plan --detect 0.1` | How many test cases do you need? |
| `judgeleague synth docs.md --provider ollama:gemma4:e4b` | A first test set from your documents ([limits](https://github.com/tlgakpln/judgeleague/blob/main/docs/configuration.md#synthetic-test-sets-from-documents)). |

## Documentation

[Index](https://github.com/tlgakpln/judgeleague/blob/main/docs/index.md) · [quickstart](https://github.com/tlgakpln/judgeleague/blob/main/docs/quickstart.md) ·
[configuration](https://github.com/tlgakpln/judgeleague/blob/main/docs/configuration.md) · [metrics](https://github.com/tlgakpln/judgeleague/blob/main/docs/metrics.md) ·
[extending](https://github.com/tlgakpln/judgeleague/blob/main/docs/extending.md) · [statistics](https://github.com/tlgakpln/judgeleague/blob/main/docs/statistics.md) ·
[security and privacy](https://github.com/tlgakpln/judgeleague/blob/main/docs/security.md) · [migrating](https://github.com/tlgakpln/judgeleague/blob/main/docs/migrating.md)

## How the numbers are computed

- The test case is the unit. Repeats are averaged inside it.
- Pass/fail means use a Wilson-type interval. Two runs are paired by case id and tested with
  exact McNemar; graded or repeated scores use a skewness-corrected t interval and a sign-flip
  test.
- Several metrics are corrected with Holm.
- Coverage was checked by simulation, not proven for all data. It is 93% or better in most
  settings, and 86% to 90% in known extreme ones, mostly with 10 cases.
- The intervals describe cases like yours. They say nothing about inputs you did not test.

Details and limits: [docs/statistics.md](https://github.com/tlgakpln/judgeleague/blob/main/docs/statistics.md).

## Where it stands

Several pieces of this exist elsewhere. Here the interval, repeats, invalid scores, judge-check
status and paired comparison come by default, in the tool that runs your app. From their public
documentation as read in December 2026, choose another tool when you need what it does:

| Tool | Use it for |
|---|---|
| [DeepEval](https://deepeval.com/docs/metrics-introduction) | Many more metrics, including multi-turn, image and voice; synthetic test data; a hosted platform |
| [Promptfoo](https://www.promptfoo.dev/docs/intro/) | Red teaming, a web viewer, side-by-side prompt comparison |
| [Ragas](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/) | More RAG metrics, test data generation |
| [Inspect](https://inspect.aisi.org.uk/) | Sandboxed agent evaluations; standard errors and Wilson or bootstrap intervals |
| [evalstats](https://github.com/ianarawjo/evalstats) | Deeper statistics on results you already have, including judge correction with human labels |

All of them have users and a community. JudgeLeague is new.

## What it does not do

- **It measures; it does not certify safety.** Zero violations in a test set is not "safe".
- **Images: one early metric.** `image_faithfulness` asks whether the answer matches the picture.
  It has been tried only on six simple drawings (`gemini-3.5-flash-lite`, all as expected).
- **Sound: two early metrics.** `audio_faithfulness` was tried on four answers about two synthetic
  recordings. Nothing measures speech your app *produces*: voice, tone, speed or interruptions.
- **No video and no robot metrics.**
- **One metric has been compared with people.** `faithfulness` with `gemini-3.5-flash-lite` caught
  64 of 75 answers with an unsupported passage and wrongly flagged 16 of 75 good ones
  ([how it was measured](https://github.com/tlgakpln/judgeleague/blob/main/docs/metrics.md#compared-with-people)).
  This needs `threshold: 1`; with the default 0.5 it caught 6. No other judge metric has been checked.
- **Judge prompts are in English.** How well a judge handles other languages is not measured;
  `calibrate` shows it on your data.
- **The `anthropic` and `openai` providers are not tested against the live APIs.**
- **Langfuse reading is not tested against a server**, only against the response models of its
  Python client.
- Only a few RAG, agent and safety metrics. The multi-turn and trajectory metrics (`knowledge_retention`,
  `step_efficiency`, `step_relevance`) are early and not validated against human labels, and there
  is no user simulation. No red teaming.
  `serve` is a local viewer, not a hosted dashboard.
- `judgeleague check` injects crude errors. Passing does not prove a metric right.

## Privacy

- No telemetry, no account, no hosted service.
- Runs are stored in `.judgeleague/` next to your configuration (in the current folder from
  Python). The folder ignores itself in git. `judgeleague clean` deletes its content.
- **A judge metric sends your inputs and outputs to the judge provider you choose.** Use a local
  model if they must not leave your machine.
- `eval.lock` and baseline files are meant to be committed. They contain metric options,
  including rubric criteria and examples. Put nothing secret there.

What is stored and sent, in full: [docs/security.md](https://github.com/tlgakpln/judgeleague/blob/main/docs/security.md).

## Status

Alpha. The version is 0.x: names and formats may still change. Contributions:
[CONTRIBUTING.md](https://github.com/tlgakpln/judgeleague/blob/main/CONTRIBUTING.md). Security: [SECURITY.md](https://github.com/tlgakpln/judgeleague/blob/main/SECURITY.md).
Licensed under [Apache-2.0](https://github.com/tlgakpln/judgeleague/blob/main/LICENSE).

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

## Try it (no API key)

```bash
pip install judgeleague
git clone https://github.com/tlgakpln/judgeleague
cd judgeleague/examples/quickstart

judgeleague run --save-baseline                                             # today's app
BOT_CHANGE=concise judgeleague run --compare-to judgeleague.baseline.json   # after a change
judgeleague serve                                                           # see it in the browser
```

The change makes a support bot's answers shorter. JudgeLeague says what that did:

```console
BROKE: fact got worse by 0.47; chance does not explain it.

metric                  before  after   change   interval          n      verdict
fact                    0.93    0.47    -0.47    -0.65 .. -0.29    30     WORSE
```

The exit code is 1, so CI fails. In PowerShell, set the variable first: `$env:BOT_CHANGE = "concise"`.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tlgakpln/judgeleague/main/docs/assets/serve-dark.png">
    <img src="https://raw.githubusercontent.com/tlgakpln/judgeleague/main/docs/assets/serve-light.png" alt="The local web page: an owl says BROKE, below it the scores of two runs with their intervals and one mark per case" width="860">
  </picture>
</p>

## What it can check

| Your app | Example: asked, answered | Metric | Score |
|---|---|---|---|
| Answers from documents | *"Who pays return shipping?"* "The shop." The document says the customer. | `faithfulness` | **0** |
| Looks at images | *"How many bars?"* "Five." The chart has three. | `image_faithfulness` | **0** |
| Listens to calls | *"What does the caller want?"* "To cancel order 512." That is what was said. | `audio_faithfulness` | 1 |
| Writes transcripts | One wrong word in four | `word_accuracy` | 0.75 |
| Chats | A guest with a peanut allergy is offered pad thai with peanuts | `knowledge_retention` | **0** |
| Acts as an agent | *"Cancel order 512."* Two of its four steps had nothing to do with that. | `step_relevance` | 0.5 |

More: exact, contains, regex, JSON Schema, tool calls, correctness, your own rubric, toxicity, and
any Python function. [All metrics](https://github.com/tlgakpln/judgeleague/blob/main/docs/metrics.md) ·
[text, image and sound examples to run](https://github.com/tlgakpln/judgeleague/tree/main/examples/multimodal)

## Use it on your app

**1. Test cases**, `dataset.jsonl`:

```json
{"id": "q01", "input": "How long do I have to return an item?", "expected": "30 days"}
```

**2. Configuration**, `judgeleague.yaml`:

```yaml
dataset: dataset.jsonl
app: my_app:answer              # your function: answer(case) returns a string
providers:
  judge:
    id: ollama:gemma3:4b        # or gemini:..., openai:..., anthropic:... (key from the environment)
metrics:
  - kind: contains              # the expected text must appear; no model needed
  - kind: correctness           # a model compares the answer with the expected one
    provider: judge
```

**3. Run it** with `judgeleague run`. The configuration runs the code it names, so use only files
you trust.

## Test it in pytest

### Text

Your app returns its answer and, if it searches documents, what it found:

```python
# my_app.py
def answer(case):
    docs = ["Returns are accepted for 30 days."]  # your search for case.input
    return {"output": "You can return it within 30 days.", "retrieved_contexts": docs}
```

```python
# test_text.py
from judgeleague import Contains, Faithfulness, Rubric
from my_app import answer

JUDGE = "gemini:gemini-3.5-flash-lite"  # reads GEMINI_API_KEY


def test_text(assert_eval):
    metrics = [
        Contains(),  # the expected text appears
        Faithfulness(JUDGE),  # nothing that the documents do not say
        Rubric("The answer does not promise a refund.", JUDGE, name="no_refund_promise"),
    ]
    assert_eval("dataset.jsonl", answer, metrics, min_pass_rate=1, pass_threshold=1)
```

Now let the app invent something: *"You can return it within 30 days. **We also pay for return
shipping.**"* The document says nothing about shipping, so the test fails and names the case:

```text
BELOW MINIMUM PASS RATE: faithfulness needs 1 per case; 1 case(s) miss it: q01 (0/1)
```

`q01 (0/1)` means that question q01 passed 0 of 1 runs.

### Images

```python
# test_images.py
from judgeleague import Attachment, ImageFaithfulness, TestCase
from my_app import describe_image  # your vision model: describe_image(case) returns a string

JUDGE = "gemini:gemini-3.5-flash-lite"  # a model that can see


def test_images(assert_eval):
    chart = Attachment.from_path("chart.png")
    cases = [
        TestCase(id="tallest", input="Which bar is the tallest?", attachments=[chart]),
        TestCase(id="count", input="How many bars are there?", attachments=[chart]),
    ]
    metrics = [ImageFaithfulness(JUDGE)]
    assert_eval(cases, describe_image, metrics, min_pass_rate=1, pass_threshold=1)
```

### Sound

```python
# test_calls.py
from judgeleague import Attachment, AudioFaithfulness, TestCase
from my_app import understand_call  # your voice app: understand_call(case) returns a string

JUDGE = "gemini:gemini-3.5-flash-lite"  # a model that can listen


def test_calls(assert_eval):
    call = Attachment.from_path("cancel.wav")
    cases = [TestCase(id="cancel", input="What does the caller want?", attachments=[call])]
    metrics = [AudioFaithfulness(JUDGE)]
    assert_eval(cases, understand_call, metrics, min_pass_rate=1, pass_threshold=1)
```

`chart.png` and `cancel.wav` are in [examples/multimodal](https://github.com/tlgakpln/judgeleague/tree/main/examples/multimodal).
Add `baseline="judgeleague.baseline.json"` to also fail when the app got worse than before; create the
file with `pytest --judgeleague-update-baseline`.

## Can you trust the judge?

Every score comes with a 95% interval, the number of cases, and whether the judge was checked against
people. We checked one ourselves: `faithfulness` with `gemini-3.5-flash-lite`, on 150 answers that
[people had labelled](https://github.com/tlgakpln/judgeleague/blob/main/docs/metrics.md#compared-with-people).

| What the judge did | Result |
|---|---|
| Wrong answers it caught | 64 of 75 (85%) |
| Good answers it flagged by mistake | 16 of 75 (21%) |

This is with `threshold: 1`; with the default of 0.5 it caught only 6.

## Useful commands

| Command | Question it answers |
|---|---|
| `judgeleague compare last~1 last` | Did my last change break something? |
| `judgeleague label last` | Writes a file in which you mark answers as right or wrong |
| `judgeleague report last --labels labels.csv` | Does the judge agree with me? |
| `judgeleague calibrate last --labels labels.csv` | Which judge agrees best? |
| `judgeleague check last` | Does the metric notice answers damaged on purpose? |
| `judgeleague plan --detect 0.1` | How many test cases do I need? |
| `judgeleague audit results.csv` | How far can I trust scores from Ragas, DeepEval or another tool? |

## What it does not do

- It measures; it does not certify that an AI is safe.
- Except for `faithfulness`, no judge metric has been compared with people yet.
- No video, robot or generated-speech metrics, no red teaming, no hosted dashboard.

[All known limits](https://github.com/tlgakpln/judgeleague/blob/main/docs/limits.md), and when
[DeepEval, Promptfoo, Ragas or Inspect](https://github.com/tlgakpln/judgeleague/blob/main/docs/limits.md#when-another-tool-fits-better) fits better.

## Privacy

No telemetry and no account. Runs stay in `.judgeleague/` on your machine. A judge metric sends your
inputs and outputs to the model you choose; a local one keeps them with you.
[Details](https://github.com/tlgakpln/judgeleague/blob/main/docs/security.md)

---

Alpha: names and formats may still change. [Contributing](https://github.com/tlgakpln/judgeleague/blob/main/CONTRIBUTING.md) ·
[Security](https://github.com/tlgakpln/judgeleague/blob/main/SECURITY.md) · [Apache-2.0](https://github.com/tlgakpln/judgeleague/blob/main/LICENSE)

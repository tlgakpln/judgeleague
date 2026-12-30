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
  <a href="https://pypi.org/project/judgeleague/"><img src="https://img.shields.io/pypi/v/judgeleague?color=5a4387&cacheSeconds=3600" alt="PyPI version"></a>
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

The example is a shop's support bot with 30 test questions. The metric `fact` asks: is the expected
fact in the answer?

```bash
pip install judgeleague
git clone https://github.com/tlgakpln/judgeleague
cd judgeleague/examples/quickstart

judgeleague run --save-baseline    # score today's bot and remember the result
```

Now change the bot so that it gives shorter answers, and compare:

```bash
BOT_CHANGE=concise judgeleague run --compare-to judgeleague.baseline.json
```

In PowerShell: `$env:BOT_CHANGE = "concise"`, then the same command without its first word.

Shorter answers lost facts. This is one of the 30 questions:

| Asked | Expected fact | Before | After |
|---|---|---|---|
| Do you sell gift cards? | 10 euros | Yes. Gift cards start at 10 euros. ✅ | Yes ❌ |

At the end of its report, JudgeLeague says whether that is a real problem or bad luck:

```console
BROKE: fact got worse by 0.47; chance does not explain it.

metric                  before  after   change   interval          n      verdict
fact                    0.93    0.47    -0.47    -0.65 .. -0.29    30     WORSE
```

| Column | Meaning here |
|---|---|
| `before`, `after` | 93% of the answers had the fact, now 47% |
| `change` | 47 points fewer |
| `interval` | The real drop is probably between 29 and 65 points (95% confidence) |
| `n` | 30 questions were compared |
| `verdict` | `WORSE`: even the smallest likely drop is a drop |

The command ends with exit code 1, so your CI stops the change.

**Not every drop is real.** With `BOT_CHANGE=friendly`, two answers get worse and one gets better. That is
too little to blame the change, so the exit code is 0:

```console
NOT PROVEN: 2 case(s) got worse, but this could be chance.
'No difference found' does not mean the runs are the same.
```

`judgeleague serve` shows the same in your browser, with every question and answer:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tlgakpln/judgeleague/main/docs/assets/serve-dark.png">
    <img src="https://raw.githubusercontent.com/tlgakpln/judgeleague/main/docs/assets/serve-light.png" alt="The local web page: an owl says BROKE, below it the scores of two runs with their intervals and one mark per case" width="860">
  </picture>
</p>

## What it can check

A score goes from 0 (wrong) to 1 (right).

| Your app | Example answer, and what is true | Metric | Score |
|---|---|---|---|
| Answers from documents | *"The shop pays return shipping."* The document says the customer pays. | `faithfulness` | **0** |
| Looks at images | *"The chart has five bars."* It has three. | `image_faithfulness` | **0** |
| Describes videos | *"The light turns green after 4 seconds."* It does. | `image_faithfulness` | 1 |
| Listens to calls | *"The caller wants to cancel order 512."* The caller says exactly that. | `audio_faithfulness` | 1 |
| Writes transcripts | One wrong word in four. | `word_accuracy` | 0.75 |
| Makes images | Asked for two red apples. The picture shows two green ones. | `requirements` | 0.5 |
| Makes speech | Should say *"Your order is on its way."* The recording says exactly that. | `speech_accuracy` | 1 |
| Chats | Offers pad thai with peanuts. The guest had mentioned a peanut allergy. | `knowledge_retention` | **0** |
| Acts as an agent | Cancels an order in four steps. Two of them had nothing to do with it. | `step_relevance` | 0.5 |

More: exact, contains, regex, JSON Schema, tool calls, correctness, your own rubric, toxicity, text
in images, image size, the length of sound and videos, and any Python function. [All metrics](https://github.com/tlgakpln/judgeleague/blob/main/docs/metrics.md) ·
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

**3. Run it.** The first command scores today's app, the second one compares after a change:

```bash
judgeleague run --save-baseline
judgeleague run --compare-to judgeleague.baseline.json
```

The configuration runs the code it names, so use only files you trust.

## Test it in pytest

### Text

Your app returns its answer and, if it searches documents, what it found:

```python
def answer(case):
    docs = ["Returns are accepted for 30 days."]  # your search for case.input
    return {"output": "You can return it within 30 days.", "retrieved_contexts": docs}
```

```python
from judgeleague import Contains, Faithfulness, Rubric
from my_app import answer

JUDGE = "gemini:gemini-3.5-flash-lite"  # reads GEMINI_API_KEY


def test_text(assert_eval):
    metrics = [
        Contains(),  # the expected text appears
        Faithfulness(JUDGE),  # nothing that the documents do not say
        Rubric("The answer does not promise a refund.", JUDGE, name="no_refund_promise"),
    ]
    assert_eval("dataset.jsonl", answer, metrics, min_pass_rate=1)
```

Now let the app invent something: *"You can return it within 30 days. **We also pay for return
shipping.**"* The document says nothing about shipping, so the test fails and names the case:

```text
BELOW MINIMUM PASS RATE: faithfulness needs 1 per case (a score passes at 1); 1 case(s) miss it: q01
  (0/1)
```

`q01 (0/1)` means that question q01 passed 0 of 1 runs. "Passes at 1" means that every statement
must be supported.

### Images

```python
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
    assert_eval(cases, describe_image, metrics, min_pass_rate=1)
```

### Video

The judge sees one picture for every second of the video, each with its time. Needs
`pip install "judgeleague[video]"`.

```python
from judgeleague import ImageFaithfulness, TestCase, video_frames
from my_app import describe_video  # your vision model: describe_video(case) returns a string

JUDGE = "gemini:gemini-3.5-flash-lite"  # a model that can see


def test_videos(assert_eval):
    frames = video_frames("light.mp4", every=1.0)
    cases = [TestCase(id="light", input="What does the traffic light do?", attachments=frames)]
    assert_eval(cases, describe_video, [ImageFaithfulness(JUDGE)], min_pass_rate=1)
```

### Sound

```python
from judgeleague import Attachment, AudioFaithfulness, TestCase
from my_app import understand_call  # your voice app: understand_call(case) returns a string

JUDGE = "gemini:gemini-3.5-flash-lite"  # a model that can listen


def test_calls(assert_eval):
    call = Attachment.from_path("cancel.wav")
    cases = [TestCase(id="cancel", input="What does the caller want?", attachments=[call])]
    metrics = [AudioFaithfulness(JUDGE)]
    assert_eval(cases, understand_call, metrics, min_pass_rate=1)
```

### Images your app makes

Write down what must be visible as yes/no questions. The judge answers each one from the picture:

```python
from judgeleague import ImageSize, Requirements, TestCase
from my_app import draw  # your image model: draw(case) returns the picture as an attachment

JUDGE = "gemini:gemini-3.5-flash-lite"  # a model that can see


def test_drawings(assert_eval):
    questions = ["Are there exactly three bars?", "Is the blue bar the tallest?"]
    prompt = "A bar chart with three bars, the blue one the tallest"
    cases = [TestCase(id="chart", input=prompt, metadata={"questions": questions})]
    metrics = [Requirements(JUDGE, source="files"), ImageSize(min_width=300)]
    assert_eval(cases, draw, metrics, min_pass_rate=1)
```

`draw` returns `{"output": "", "attachments": [Attachment.from_path("drawing.png")]}`.

`chart.png`, `light.mp4` and `cancel.wav` are in [examples/multimodal](https://github.com/tlgakpln/judgeleague/tree/main/examples/multimodal).
Add `baseline="text.baseline.json"` to also fail when the app got worse than before; create the
file with `pytest --judgeleague-update-baseline`. Every test, and every `parametrize` case, needs
its own baseline file: a shared one is overwritten.

## Can you trust the judge?

Every score comes with a 95% interval, the number of cases, and whether the judge was checked against
people. We checked one ourselves: `faithfulness` with `gemini-3.5-flash-lite`, on 150 answers that
[people had labelled](https://github.com/tlgakpln/judgeleague/blob/main/docs/metrics.md#compared-with-people).

| What the judge did | Result |
|---|---|
| Wrong answers it caught | 64 of 75 (85%) |
| Good answers it flagged by mistake | 16 of 75 (21%) |

So a failed answer is worth a look, not a final verdict. One
unsupported statement fails the answer here, which is the default. If you set `threshold: 0.5`, half
of the statements may be unsupported, and the judge caught only 6 of the 75.

## Useful commands

| Command | Question it answers |
|---|---|
| `judgeleague compare last~1 last` | Did my last change break something? |
| `judgeleague label last` | Writes a file in which you mark answers as right or wrong |
| `judgeleague report last --labels labels.csv` | Does the judge agree with me? |
| `judgeleague calibrate last --labels labels.csv` | Which judge agrees best? |
| `judgeleague check last` | Does the metric notice answers damaged on purpose? |
| `judgeleague plan --detect 0.1` | How many test cases do I need? |
| `judgeleague questions prompts.jsonl --provider … --out dataset.jsonl` | What should I check in each generated image? Drafts the questions for you to review. |
| `judgeleague audit results.csv` | How far can I trust scores from Ragas, DeepEval or another tool? |

## What it does not do

- It measures; it does not certify that an AI is safe.
- Except for `faithfulness` and `correctness`, no judge metric has been compared with people yet.
- Video is judged by still frames only, not its sound or motion. No robot metrics, no score for how natural speech or how good a picture is, no red teaming, no hosted dashboard.

[All known limits](https://github.com/tlgakpln/judgeleague/blob/main/docs/limits.md), and when
[DeepEval, Promptfoo, Ragas or Inspect](https://github.com/tlgakpln/judgeleague/blob/main/docs/limits.md#when-another-tool-fits-better) fits better.

## Privacy

No telemetry and no account. Runs stay in `.judgeleague/` on your machine. A judge metric sends your
inputs and outputs to the model you choose; a local one keeps them with you.
[Details](https://github.com/tlgakpln/judgeleague/blob/main/docs/security.md)

---

Alpha: names and formats may still change. [Contributing](https://github.com/tlgakpln/judgeleague/blob/main/CONTRIBUTING.md) ·
[Security](https://github.com/tlgakpln/judgeleague/blob/main/SECURITY.md) · [Apache-2.0](https://github.com/tlgakpln/judgeleague/blob/main/LICENSE)

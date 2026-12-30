# Extending JudgeLeague

Every Python block on this page is run, top to bottom, by `tests/test_docs.py`. None of them
needs a network or a key.

## A metric as a function

```python
from judgeleague import Contains, TestCase, evaluate, metric


@metric
def fits_in_80_characters(case, sample):
    """The answer is short."""
    return len(sample.output) <= 80


def answer(case):
    return "You have 30 days to return it."


cases = [TestCase(id="q1", input="How long can I return an item?", expected="30 days")]
run = evaluate(cases, answer, [fits_in_80_characters, Contains(name="fact")], store=None, lock=None)
assert [score.value for score in run.scores] == [1, 1]
```

- `store=None, lock=None` writes no run database and no `eval.lock`.
- The function gets the `TestCase` and the `Sample` (`sample.output`, `sample.retrieved_contexts`,
  `sample.steps`). It may be `async`.
- Return a bool, a number from 0 to 1, or a `MetricResult`. Anything else is an **invalid**
  score. So is an exception. Invalid is not 0.
- The function name is the metric name. A `judgeleague.yaml` can name it if the module that
  holds your app defines or imports it.

## A metric as a class

Use a class when the metric has options.

```python
from judgeleague import BaseMetric, MetricResult, create_metric, register


@register("max_words")
class MaxWords(BaseMetric):
    """The answer has at most `limit` words."""

    def __init__(self, limit: int = 20, name: str | None = None) -> None:
        super().__init__(name)
        self.limit = limit

    async def _evaluate(self, case, sample, repeat):
        count = len(sample.output.split())
        return MetricResult(value=int(count <= self.limit), reason=f"{count} words")


run = evaluate(cases, answer, [MaxWords(limit=5, name="brief")], store=None, lock=None)
assert run.scores[0].value == 0 and run.scores[0].reason == "7 words"
assert create_metric("max_words", limit=9).limit == 9
```

- Implement `_evaluate`. `score()` calls it and turns an exception into an invalid score.
- Call `super().__init__(name)`.
- `@register` makes `kind: max_words` work in the YAML file. The constructor options are the
  keys there.
- The options are written to `eval.lock`, so they must be JSON data. An option whose name ends in
  `key`, `token`, `secret` or `password` is refused.
- Change the class attribute `version` when the scoring logic changes.
- A score of 0.5 or more passes. A metric whose kind is your own always starts from there: set
  `threshold` in the YAML file or `pass_threshold` in Python to change it.

To judge with your own criteria, do not write a class. Use `Rubric(criteria=..., provider=...)`.
The judge prompts of the built-in metrics are files inside the package, so a subclass of
`JudgeMetric` outside the package has no prompt of its own.

## Your own provider

A judge metric accepts any object with an `id`, an async `complete()` and an async `aclose()`.
This one calls a plain function in place of a model:

```python
from judgeleague import Completion, Correctness


def my_model(messages):
    """Stands for your own client: it gets the chat messages and returns the reply text."""
    return '{"reasoning": "Both say 30 days.", "verdict": "pass"}'


class MyProvider:
    id = "mine:rules-v1"  # "kind:model"; recorded as the judge of every score

    async def complete(self, messages, *, repeat=0, **params):
        text = my_model(messages)
        return Completion(text=text, model="rules-v1", stop_reason="stop", latency_ms=0.0)

    async def aclose(self):
        pass


run = evaluate(cases, answer, [Correctness(provider=MyProvider())], store=None, lock=None)
assert run.scores[0].value == 1
```

- `messages` are `judgeleague.Message` objects: the judge instructions first, then the data.
- Set `stop_reason` to `"length"` or `"refusal"` when the model did not finish. The score is then
  invalid.
- Set `input_tokens`, `output_tokens` and `cost_usd` if you know them. A cost limit can only count
  what you report.
- The built-in cache does not cover your provider.
- The YAML file cannot name it. Use it from Python.
- A server that speaks the OpenAI chat API needs no code: `provider: vllm:my-model` with
  `base_url` under `providers`.

## A new importer

You do not need to change the package. Convert your file to CSV or JSONL and read that.

```python
import json
from pathlib import Path

from judgeleague import load_results, trust_report

log = "How long can I return an item?|30 days.|1\nDo you ship abroad?|No.|0\n"
Path("app.log").write_text(log, encoding="utf-8")

rows = [line.split("|") for line in Path("app.log").read_text("utf-8").splitlines()]
with open("results.jsonl", "w", encoding="utf-8") as file:
    for question, output, passed in rows:
        row = {"input": question, "output": output, "helpful": int(passed)}
        file.write(json.dumps(row) + "\n")

run, labels = load_results("results.jsonl")
reports = trust_report(run, labels)
assert reports[0].metric == "helpful" and reports[0].n == 2
```

To add a format to the package itself:

1. Add `src/judgeleague/importers/<tool>.py` with `matches(path, encoding)` and
   `read(path, encoding, scores, columns)`. `read` returns `(column names, rows, options)` for
   `files.build()`. `importers/phoenix.py` is an example.
2. Add it to `FORMATS` and `_OWN` in `importers/__init__.py`.
3. Do not import the other tool's library. Do not execute anything from the file.
4. Add a small synthetic file under `tests/`.

## A new prompt language

A language is a folder of prompts inside the package. It is a change to the package, not a
runtime plugin.

1. Copy `src/judgeleague/metrics/prompts/en/` to `prompts/<code>/` and translate the text.
2. Keep the file names, the YAML keys, the `$placeholders` and the JSON field names
   (`reasoning`, `verdict`, `score`) as they are.
3. The folder holds: `judge.yaml`, `answer_relevance.yaml`, `audio_faithfulness.yaml`,
   `context_precision.yaml`, `context_recall.yaml`, `correctness.yaml`, `faithfulness.yaml`,
   `image_faithfulness.yaml`, `image_text.yaml`, `requirements.yaml`, `rubric.yaml`, `speech_accuracy.yaml`,
   `task_completion.yaml`, `toxicity.yaml`, `step_relevance.yaml`, `knowledge_retention.yaml`.
4. `lang: <code>` then works for every judge metric.
5. For test set generation and `questions`, add `src/judgeleague/synth/prompts/<code>/`
   (`generate.yaml`, `questions.yaml`) too.
6. Say that it is not validated until a person has labelled outputs in that language and
   `judgeleague calibrate` shows how well the judge agrees.

Without a change to the package you can still judge text in another language: the criteria of
`rubric` may be written in it.

# Coming from Ragas, DeepEval or Promptfoo

Start with `audit`. It reads the scores you already have and says how far they can be trusted.
Nothing is rewritten, no model is called, and the other tool is not imported. Move metrics over
later, if the report gives you a reason.

Statements about the other tools come from their documentation as read in December 2026. Those
tools change quickly, so check their pages. A similar name does not mean an equal score: prompts,
formulas and judges differ. Do not compare numbers across tools.

`audit` reads a score as **higher is better**, from 0 to 1. For a score where lower is better,
write `1 - score` to the file first. Use `--scale LOW:HIGH` for other ranges.

## Ragas

### Audit

Save the result as CSV (`result.to_pandas().to_csv("results.csv", index=False)`), then:

```bash
judgeleague audit results.csv
judgeleague audit results.csv --label faithfulness=human   # a column of your own labels
```

The sample fields and the metric columns are recognised. An imported score passes at 0.5, also in a
column named `faithfulness`; our own `faithfulness` passes at 1. `noise_sensitivity` is
[lower is better](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/noise_sensitivity/):
turn it round first.

### Metrics

[Ragas metric list](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/).

| Ragas | JudgeLeague | Difference |
|---|---|---|
| `Faithfulness` | `faithfulness` | One call splits and checks. |
| `AnswerRelevancy` (`ResponseRelevancy`) | `answer_relevance` | A direct 1-5 judgement. Ragas generates questions and compares embeddings. |
| `ContextPrecision` | `context_precision` | Rank-weighted precision against `expected`. |
| `ContextUtilization` | none | Ragas ranks against the response. |
| `ContextRecall` | `context_recall` | Supported statements of the reference. |
| `AnswerCorrectness`, `FactualCorrectness` | `correctness` | Pass or fail. No claim-level F1. |
| `ToolCallAccuracy`, `ToolCallF1` | `tool_correctness` | No model. |
| `AgentGoalAccuracyWithReference`, `...WithoutReference` | `task_completion` | The reference is not used. |
| `AspectCritic`, `RubricsScore`, `DiscreteMetric` | `rubric` | Pass/fail or 1-5, from your criteria. |

No equivalent here: context entity recall, noise sensitivity, context relevance, response
groundedness, answer accuracy, semantic similarity (embeddings), BLEU, ROUGE, CHRF, SQL metrics,
topic adherence, summarization and multimodal metrics.

Column names that Ragas 0.4.4 writes, and the field names, are listed in
[metrics](metrics.md#coming-from-ragas).

## DeepEval

### Audit

Have DeepEval write its test run to a folder. Its documentation names
[`results_folder`](https://deepeval.com/docs/evaluation-flags-and-configs) of `DisplayConfig`, or
the environment variable `DEEPEVAL_RESULTS_FOLDER`. Then:

```bash
judgeleague audit test_run_20260101_120000.json
```

Scores, judge model names, latency and cost are read. Conversational test cases are not.
DeepEval's current documentation says that
[toxicity](https://deepeval.com/docs/metrics-toxicity) and
[hallucination](https://deepeval.com/docs/metrics-hallucination) are higher-is-better. We could
not verify this for older releases: check the direction of safety scores in old files.

### Metrics

[DeepEval metric list](https://deepeval.com/docs/metrics-introduction).

| DeepEval | JudgeLeague | Difference |
|---|---|---|
| `FaithfulnessMetric` | `faithfulness` | DeepEval counts claims that do not contradict the context. Here a claim must be supported, so scores can be lower. |
| `AnswerRelevancyMetric` | `answer_relevance` | A 1-5 judgement instead of a share of relevant statements. |
| `ContextualPrecisionMetric` | `context_precision` | |
| `ContextualRecallMetric` | `context_recall` | |
| `HallucinationMetric` | `faithfulness` (nearest) | Theirs is counted per context document. |
| `GEval` | `rubric` | Give one criteria text. No generated evaluation steps. |
| `ToxicityMetric` | `toxicity` | 1 means not toxic in both. One verdict per output here. |
| `TaskCompletionMetric` | `task_completion` | DeepEval needs tracing. Here your app returns its steps. |
| `ToolCorrectnessMetric` | `tool_correctness` | No model, no check of tool choice against available tools. |
| `JsonCorrectnessMetric` | `json_schema` | A JSON Schema. From pydantic: `Model.model_json_schema()`. |

No equivalent here: contextual relevancy, bias, summarization, PII leakage, non-advice, misuse,
role violation, argument correctness, plan adherence and quality, DAG, and the conversational,
voice and image metrics. `rubric` can judge some of these, with criteria that you write and check
against labels. `step_efficiency` (repeated tool calls) and `step_relevance` cover only part of
what step efficiency means.

Field names: `actual_output` is returned by your app as `output`, `expected_output` is
`expected`, `retrieval_context` is returned as `retrieved_contexts`, and `context` is the
`contexts` of the test case.

## Promptfoo

### Audit

There is no Promptfoo importer. Write JSON with
[`promptfoo eval --output promptfoo.json`](https://www.promptfoo.dev/docs/configuration/outputs/)
and turn it into JSONL, one prompt and one provider per file:

```python
import json

with open("promptfoo.json", encoding="utf-8") as file:
    items = json.load(file)["results"]["results"]

first = (items[0].get("promptIdx"), items[0].get("provider"))
with open("results.jsonl", "w", encoding="utf-8") as file:
    for item in items:
        if (item.get("promptIdx"), item.get("provider")) != first:
            continue
        output = (item.get("response") or {}).get("output", "")
        row = {
            "input": json.dumps(item.get("vars"), ensure_ascii=False, sort_keys=True),
            "output": output if isinstance(output, str) else json.dumps(output),
        }
        for part in (item.get("gradingResult") or {}).get("componentResults") or []:
            assertion = part.get("assertion") or {}
            if name := assertion.get("metric") or assertion.get("type"):
                row[name] = part.get("score")
        file.write(json.dumps(row) + "\n")
```

```bash
judgeleague audit results.jsonl
```

Two assertions of one type share a column in this script: give them a `metric` name each. The
script was written from the documented field names and tested on a hand-made file, not on the
output of a Promptfoo run. Check a few rows.

### Assertions

[Promptfoo assertion list](https://www.promptfoo.dev/docs/configuration/expected-outputs/).

| Promptfoo | JudgeLeague | Difference |
|---|---|---|
| `equals` | `exact` | |
| `contains`, `icontains` | `contains` | `ignore_case: true` for the second. |
| `contains-all`, `contains-any` | `contains` | `texts` with `mode: all` or `any`. |
| `regex` | `regex` | |
| `is-json` with a schema | `json_schema` | |
| `levenshtein` | `similarity` | A score from 0 to 1, not a maximum distance. |
| `llm-rubric`, `g-eval` | `rubric` | |
| `factuality` | `correctness` | Pass or fail against `expected`. |
| `answer-relevance` | `answer_relevance` | |
| `context-faithfulness` | `faithfulness` | |
| `context-recall` | `context_recall` | |
| `tool-call-f1` | `tool_correctness` | Arguments are checked too by default. |
| `python` | your own [`@metric`](extending.md) | |

No equivalent here: `similar` (embeddings), `context-relevance`, `contains-json`, `javascript`,
`ruby`, `webhook`, ROUGE, BLEU, METEOR, perplexity, `latency` and `cost` as pass/fail,
`moderation`, `classifier`, `select-best`, `max-score`, trace and trajectory assertions, and red
teaming. There is also no weighted total score, on purpose: each metric is reported by itself.

## Next

Run your app with `judgeleague run` ([quickstart](quickstart.md)), or keep your own tool for
running and use `judgeleague audit --compare-to old.csv new.csv` to ask whether a change is real.

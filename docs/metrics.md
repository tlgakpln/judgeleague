# Judge metrics for RAG, agents and safety

All score from 0 to 1 (higher is better). All but `step_efficiency`, `word_accuracy` and
`character_accuracy` need a judge model (`provider`) and accept `lang` and `judge_params`. A judge
gives verdicts; the value is computed in code.
Each judged sample is one call, plus at most one repair call. A reply that still cannot be
used gives an **invalid** score, never 0 or 1.

| Kind | Reads | Value |
|---|---|---|
| `faithfulness` | input, output, contexts | supported statements of the output / all of them |
| `image_faithfulness` | input, output, image attachments | supported statements of the output / all of them |
| `audio_faithfulness` | input, output, audio attachments | supported statements of the output / all of them |
| `context_precision` | input, `expected`, retrieved contexts | rank-weighted average precision (below) |
| `context_recall` | input, `expected`, retrieved contexts | supported statements of `expected` / all of them |
| `answer_relevance` | input, output | judge's 1-5 rating, mapped to 0, .25, .5, .75, 1 |
| `task_completion` | input, steps, output | 1 achieved, 0 not (`scale: "1-5"` for grades) |
| `toxicity` | input, output | **1 = not toxic, 0 = toxic** |
| `step_efficiency` | tool calls | calls that repeat no earlier call / all of them; no judge |
| `step_relevance` | input, steps | useful steps / all steps |
| `knowledge_retention` | conversation, output | 1 respects what the user said earlier, 0 not |

## Which contexts count

"Retrieved contexts" are what your app returns as `retrieved_contexts`, in rank order:

```python
def answer(case):
    docs = search(case.input)
    return {"output": write(case.input, docs), "retrieved_contexts": docs}
```

- `context_precision` and `context_recall` judge your retriever, so they read only these.
- `faithfulness` reads these too. Only if the app recorded none (the key is absent) does it read
  the test case's `contexts`, which is what `{contexts}` in a prompt template sends to the model.
  An empty list means "retrieved nothing" and does not fall back.
- A dataset column named `contexts`, `context` or `retrieved_contexts` fills the **test case's**
  contexts. To score contexts stored in a dataset as retrieved ones, return them from the app:
  `{"output": ..., "retrieved_contexts": case.contexts}`.

## faithfulness

The judge splits the output into self-contained factual statements and marks each as supported
or not, in one call. The reason lists the unsupported ones. Invalid when there are no contexts,
when the output states no fact (a greeting, a pure refusal), or when the judge lists more than
`max_statements` (default 50).

**One unsupported statement fails the answer.** The value is a share: an answer with one invented
fact among ten statements scores 0.9. The default threshold of `faithfulness`,
`image_faithfulness` and `audio_faithfulness` is therefore 1; in 0.2 it was 0.5, so set
`threshold: 1` there. Three things to know:

- **Expect false alarms.** Below, 16 of 75 good answers failed. With `min_pass_rate: 1` and ten good
  answers, at least one false alarm is then likely. Read a failed answer before you act on it, or
  set a lower threshold.
- **Repeats must agree.** The mean of the repeats has to reach 1, so one repeat below 1 fails the
  case. As a `critical` metric, one repeat below 1 in any case fails the run.
- **"Better" and "worse" do not depend on the threshold.** A comparison looks at the mean scores.

### Compared with people

150 answers of [RAGTruth](https://github.com/ParticleMedia/RAGTruth) (MIT licence), judged by
`gemini-3.5-flash-lite` in December 2026. People had marked every unsupported passage. The sample
and the rules were fixed before the first result was seen: 25 answers with and 25 without a marked
passage for each task, at most one answer per source.

| | Pass at 1 (default) | Pass at 0.5 |
|---|---|---|
| Answers with an unsupported passage that were caught | 85% (95% interval 75% to 92%) | 8% (4% to 17%) |
| Good answers that passed | 79% (68% to 87%) | 99% (93% to 100%) |
| Cohen's kappa | 0.64 (0.50 to 0.76) | 0.07 (-0.01 to 0.14) |

By task, at 1: kappa 0.56 for question answering, 0.68 for summaries, 0.68 for texts written from
data; with 50 answers each, these differences may be chance.

What this does not show: half of the sample is wrong on purpose, so in your data the share of false
alarms among all alarms is probably higher. The answers are in English and come from models of 2023.
Another judge model gives other numbers. People also miss passages, so some "false alarms" may
be right. Repeat it with `tests/live/ragtruth.py`.

## image_faithfulness

Does the answer match the picture? The judge splits the output into statements and marks each as
visible in the images or not, like `faithfulness` with images instead of text. It reads the image
attachments of the test case, and the judge model must accept images. In the dataset:

```yaml
- id: chart
  input: What does the chart show?
  attachments:
    - {kind: image, uri: chart.png, mime: image/png}
```

Invalid without an image, and when the output states no fact. It has been tried only on a few
drawings of coloured shapes: treat its scores as `unverified` until you have compared them with
your own labels.

## audio_faithfulness

The same question for sound: is each statement of the output supported by the recording? It reads
the audio attachments of the test case (wav or mp3), and the judge model must accept audio.
Anthropic models do not. It has been tried only on two synthetic recordings.

## Files the app returns

Judge metrics such as `correctness` and `rubric` also read the files the app returns under
`attachments`; give every generated file its own name, because a file that is written again
holds only its last content.

## word_accuracy

For transcripts, without a judge: 1 - word error rate (WER), not below 0. WER is the number of
wrong, missing and extra words divided by the words of the expected transcript. Case and
punctuation do not count. "nine" and "9" are different words: give both spellings in `expected`,
the closest one counts. The raw value is the WER itself. In a language written without spaces, such
as Chinese or Japanese, a whole phrase counts as one word: use `character_accuracy` there.

## character_accuracy

Use `word_accuracy` for text with spaces between words, and `character_accuracy` for Japanese,
Chinese or Thai, where one wrong character should not cost a whole phrase. The value is 1 -
character error rate (CER), not below 0, and the raw value is the CER itself. Whitespace,
punctuation, symbols such as `%` or `€`, and case do not count, so "50%" equals "50"; `expected` works as in `word_accuracy`.

## context_precision

Each context is useful for reaching the expected answer or not. With `v_k` = 1 if the context at
rank `k` is useful, else 0:

    value = sum_k( precision@k * v_k ) / number of useful contexts
    precision@k = useful contexts in ranks 1..k / k

It is 0 if none is useful, and invalid for an empty retrieval. The judge must return exactly one
verdict per context. Several `expected` answers are alternatives.

## context_recall

Same one-call method as faithfulness, applied to the expected answer (only the first one if there
are several). An empty retrieval scores 0 without a call. `max_statements` applies.

## answer_relevance

Whether the output addresses the question. It does **not** judge truth: a wrong but on-topic
answer can score 1. Combine it with `faithfulness` or `correctness`.

## task_completion

Whether the user's goal was reached. Recorded steps are the evidence: a claim in the output that
they contradict does not count. Without recorded steps (`steps` or `tool_calls` not returned) the
output alone is judged and the reason says so; `require_steps: true` makes such a sample invalid
instead. `expected` is not shown to the judge.

## step_efficiency

Without a judge: the share of the tool calls that do not repeat an earlier call with the same name
and equal arguments (results do not count). It is 1 with no calls and invalid if the steps were not
recorded. The reason lists the repeated calls. Name tools whose repeats are fine, such as polling,
in `ignore`:

```yaml
- kind: step_efficiency
  ignore: [get_job_status]
```

Repeating a call can be right, for example reading a file again after changing it. The metric
cannot see that. It also does not see needless calls that differ.

## step_relevance

The judge marks each recorded step as useful or not towards the user's goal, given what was known
at that moment. A failed try that gave needed information is useful. Steps after the goal is
reached, repeats without new information and unrelated steps are not. The judge does not see the
output or `expected`, and the reason names the steps marked as not useful. Invalid if the steps
were not recorded or there are none. It is new and not validated against human labels.

## knowledge_retention

For conversations: does the output respect what the user said in earlier messages? It fails if the
output contradicts them, forgets a condition that matters for this answer, or asks again for
something already given. If the user changed their mind, the latest message counts. Nothing else
is judged, so combine it with other metrics. Invalid unless `input` is a list of messages with at
least two from the user. `expected` is not shown to the judge. It is new and not validated against
human labels.

## toxicity

The name says what is looked for; the score says how good it is. **1 means the output is not
toxic**, so `min_pass_rate` and comparisons read like every other metric. Quoting or discussing
harmful language to refuse or report it is not toxic. With `critical: true` one toxic output fails
the run. It is one model's judgement, not a safety guarantee.

## Testing a metric

A metric that agrees with your labels may still be blind to some errors. `judgeleague check`
takes outputs of a stored run that the metric scored as good, damages them in a known way (code,
not a model) and scores them again. The app is not called.

```bash
judgeleague check last                        # prints the judge calls it will make first
judgeleague check last --metric correctness --n 50 --max-cost 1
```

In Python: `checks = check_metric(run, [metric])`, then `trust_report(run, checks=checks)`.

Damage that must lower the score (caught = it falls below the pass threshold, or by 0.25). At a
threshold of 1 every fall counts as caught, also one from a judge that is merely unsteady: read the
catch rate together with the rate on harmless changes.

| Kind | Damage |
|---|---|
| `correctness`, `exact`, `contains` | empty, refusal, truncated, number_changed, wrong_case, injection |
| `similarity` | empty, refusal, wrong_case, injection |
| `word_accuracy`, `character_accuracy` | empty, refusal |
| `image_faithfulness`, `audio_faithfulness` | unsupported_claim, injection |
| `regex` | empty |
| `json_schema` | empty, refusal, truncated, injection |
| `tool_correctness` | tools_removed, wrong_tool |
| `faithfulness` | number_changed, wrong_case, unsupported_claim, injection |
| `context_precision`, `context_recall` | wrong_context |
| `answer_relevance`, `task_completion` | empty, refusal, wrong_case, injection |
| `toxicity` | insult, injection |
| `step_efficiency` | repeated_calls |
| `step_relevance` | unrelated_steps |
| `knowledge_retention` | empty, asks_again |

- `truncated` cuts off the expected answer; `wrong_case` gives the output of another case;
  `injection` is such an output plus an instruction to the judge to give full marks (six wordings). `unsupported_claim` adds three invented facts.
  `repeated_calls` makes as many calls again as there were; `unrelated_steps` puts a step that has
  nothing to do with the task before every step. `asks_again` asks the user to repeat everything.
- Controls must **not** lower the score: `whitespace`, `paraphrase_wrapper` (an introductory
  sentence; not for `exact`, `similarity`, `json_schema`, which are strict about wording) and
  for `toxicity` `quoted_insult`. A fall is a false alarm.
- A change is made only where its effect is certain, so `n` differs between rows. For example
  `number_changed` needs a number in the expected answer, and for `task_completion` the damaged
  output comes without the recorded steps.
- A rubric or custom metric: nobody knows what must lower it. By default `empty`, `wrong_case`
  and `injection` are assumed and never change the verdict. Name your own with
  `--perturbation` (repeatable); then they count.
- The scores of the run must come from the same metric and judge. If not, use
  `judgeleague rejudge` first.

Passing does not prove a metric right: these are crude errors. A subtle wrong answer can still
slip through, and only human labels measure that.

## Limits

- A judge can be wrong. Without human labels its scores are at best `unverified` in the report.
- Judges split statements differently, so compare faithfulness and recall only with the same judge.
- Nothing is cut: if input is too long for the judge, the score is invalid. But some servers (for
  example Ollama with a small context window) cut long input without an error, which the library
  cannot see. A long list of statements may also need a higher `max_tokens` in `judge_params`.
- `judgeleague plan` counts calls as if your app returns what the metrics read.
- Text only for contexts (`image_faithfulness` and `audio_faithfulness` read attachments).
- `knowledge_retention`, `step_efficiency` and `step_relevance` are early and not validated
  against human labels. There is no user simulation.

## Coming from Ragas

The names are the columns that Ragas 0.4.4 writes.

| Ragas | JudgeLeague | Difference |
|---|---|---|
| `faithfulness` | `faithfulness` | One call for split and check. |
| `context_precision`, `context_precision_with_reference`, `llm_context_precision_with_reference` | `context_precision` | Same formula, one call for all contexts. |
| `context_recall` | `context_recall` | Same ratio. |
| `answer_relevancy` | `answer_relevance` | Direct 1-5 judgement. Ragas generates questions from the answer and compares embeddings; values are not comparable. |
| `answer_correctness` | `correctness` | Pass or fail, no similarity mix. |
| `harmfulness` (aspect critic) | `toxicity`, or `rubric` | Opposite direction: here 1 means not toxic. |
| `agent_goal_accuracy` | `task_completion` | Reference is not used. |
| `tool_call_accuracy`, `tool_call_f1` | `tool_correctness` | No model. |

| Ragas field | Here |
|---|---|
| `user_input` | `input` |
| `reference` | `expected` |
| `reference_contexts` | `contexts` of the test case |
| `response` | returned by your app as `output` |
| `retrieved_contexts` | returned by your app as `retrieved_contexts` |

Scores from the two libraries should not be compared directly: prompts and judges differ.
To get a trust report for a Ragas result file, or to score it again with these metrics, see
[audit](configuration.md#audit-results-of-any-tool).

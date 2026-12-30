# Judge metrics for RAG, agents and safety

All score from 0 to 1 (higher is better). All but `step_efficiency`, `word_accuracy`,
`character_accuracy`, `image_size`, `audio_quality` and `video_format` need a judge model (`provider`) and accept
`lang` and `judge_params`. A judge gives verdicts; the value is computed in code.
Each judged sample is one call, plus at most one repair call. A reply that still cannot be
used gives an **invalid** score, never 0 or 1.

| Kind | Reads | Value |
|---|---|---|
| `faithfulness` | input, output, contexts | supported statements of the output / all of them |
| `image_faithfulness` | input, output, image attachments | supported statements of the output / all of them |
| `audio_faithfulness` | input, output, audio attachments | supported statements of the output / all of them |
| `speech_accuracy` | recordings the app returns, `expected` | 1 - word (or character) error rate of what is said in them |
| `image_text` | images the app returns, `expected` | 1 - character error rate of the text drawn in them |
| `image_size` | images the app returns | 1 size and shape as wanted, 0 not; no judge |
| `audio_quality` | WAV files the app returns | 1 within the limits, 0 not; no judge |
| `video_format` | videos the app returns | 1 within the limits, 0 not; no judge |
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

## correctness

Does the answer mean the same as `expected`? A judge compares the two. If `expected` is a short text
that a right answer nearly always contains, try `contains` first: it is free.

150 answers of [EVOUNA](https://github.com/wangcunxiang/QA-Eval) (Apache-2.0, questions of Natural
Questions), judged by `gemini-3.5-flash-lite` in December 2026. The sample and the rules were fixed
before the first result was seen: 15 answers that people called right and 15 that they called wrong
from each of five systems, one answer per question.

| | `correctness` | `contains` |
|---|---|---|
| Right answers that passed | 92% (95% interval 83% to 96%) | 73% (62% to 82%) |
| Wrong answers that were caught | 88% (79% to 94%) | 96% (89% to 99%) |
| Cohen's kappa | 0.80 (0.69 to 0.90) | 0.69 (0.57 to 0.81) |

On these short factual answers the judge's lead over a plain text search may be chance: where the two
differed, the judge sided with people 16 times and `contains` 8 times (exact test, p = 0.15).

What this does not show: we picked as many wrong answers as right ones, which your data may not have.
The answers are short, in English and from systems of 2023; longer answers were not tried. The
questions are public, so the judge may have seen the answers in training. Another judge model gives other numbers.
Several of the 15 disagreements look like mistakes in the labels; they were counted against the judge
all the same. Repeat it with `tests/live/evouna.py`.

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

## Video

A video is judged by still frames of it. Give the frames as image attachments with their time `at`,
in seconds and in order; the judge sees each with its time.

`video_frames` takes them out of a video file. It needs PyAV:
`pip install "judgeleague[video]"`.

```python
from judgeleague import TestCase, video_frames

frames = video_frames("clip.mp4", every=1.0)  # one frame a second
case = TestCase(id="clip", input="What happens?", attachments=frames)
```

- For each moment 0, `every`, 2 x `every`, ... it takes the frame on screen then; `at` is that moment,
  counted from the first frame.
- A video whose time goes back (recordings joined without converting them) or that is stored mirrored
  is refused.
- Frames are PNG files with square pixels, turned upright, no side longer than `max_size` (768).
- A video that would give more than `max_frames` (60) is refused; nothing is cut off. Use a larger
  `every`.
- A file that was cut off may give fewer frames without an error (MKV, WebM); `video_format` with
  `min_duration` finds that.
- They are kept under `.judgeleague/frames` (`cache_dir`), so the same video is decoded once.

A case file lists them like this:

```json
{"id": "clip", "input": "What happens?", "attachments": [
  {"kind": "image", "uri": "clip/000.png", "mime": "image/png", "at": 0},
  {"kind": "image", "uri": "clip/001.png", "mime": "image/png", "at": 1}
]}
```

- `image_faithfulness` then checks statements about the video, times included. A time counts as right
  up to one gap between frames before or after the two frames the change lies between, so it can be off
  by almost two gaps.
- `requirements` (`source: files`) and `image_text` take the frames your app returns the same way. A
  text that stays on screen, or comes back, is read once: write it once in `expected`.
- Only these three metrics tell the judge that the frames are one video. Others, such as `rubric`,
  show them with their times; say in your criteria that they are frames of a video.
- What happens between two frames is not seen: how often something moved, a short flash, how smooth
  the motion is. `image_faithfulness` counts such a statement ("it jumps twice") as wrong, even if it
  is true. The sound is not judged either.
- Next to frames, the video file itself is left out. Without frames, a video is invalid. One case
  holds the frames of one video.

Tried with `gemini-3.5-flash-lite` on two clips drawn by code that the prompt had not been tuned on,
with 24 statements, half of them false: 22 as expected (95% interval about
74% to 98%). Every answer was one sentence. It accepted a time that was 20 seconds off
and rejected a true "does not change its position". Real footage has not been tried.

## audio_faithfulness

The same question for sound: is each statement of the output supported by the recording? It reads
the audio attachments of the test case (wav or mp3), and the judge model must accept audio.
Anthropic models do not. It has been tried only on two synthetic recordings.

## requirements

Does the output have what this very case asked for? Made for generated images and recordings, and
usable for text. Each case brings its own yes/no questions, so two versions of your app sit the
same exam. (`rubric` applies one text to all cases.) The value is the share of questions answered as
expected.

```json
{"id": "ball", "input": "Draw a red ball on a table. No people.", "questions": [
  {"id": "ball", "q": "Is there exactly one ball?"},
  {"q": "Is the ball red?", "needs": "ball"},
  {"q": "Is there a person?", "expect": "no"}
]}
```

- `source: files` shows the judge only the files that the app returned, `source: text` only the
  output text. The judge never sees the input and is not told which answer is right.
- `expect` is `yes` unless you write `no`. If a thing is not there at all, the answer is "no".
- `needs` names an earlier question. If that one is not met, this one is not met either. Use it for
  the properties of a thing you asked for, not with `expect: no`.
- No file, or an empty text, scores 0. If the judge can answer none of the questions, the score is
  invalid. A single "unclear" counts as not met.
- The default threshold is 1: every question is a requirement. Each question also adds a chance of a
  judge error, so ask few and clear ones. If a judge is wrong on 5% of the questions, a perfect
  output fails 19% of the time with 4 questions and 34% with 8.
- Give every case an `id`. A comparison warns when the questions of a case have changed.
- In a CSV file, write the questions as a JSON list in the cell.
- [`judgeleague questions`](configuration.md#drafting-the-questions-of-requirements) drafts them
  from the inputs into a new file, for you to review.
- The judge sees the content of a local file, not its name. The address of a remote file is sent as
  it is, so it should not contain the wish.
- `judgeleague check` swaps in the output of another case. If two cases ask alike, that output rightly
  meets some of the questions, so a good judge can stay under a catch rate of 1.

It is not validated against human labels.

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

## speech_accuracy

Does a generated recording say the right words? Your app returns the recording under `attachments`;
`expected` holds the words it should say. The judge (it must accept audio) only writes down what it
hears and is shown neither the input nor `expected`. Code compares.

```yaml
metrics:
  - kind: speech_accuracy
    provider: gemini:<model>
    unit: word   # or character, for Japanese, Chinese or Thai
```

- The value is 1 - error rate against the closest `expected`, not below 0. Case and punctuation do not
  count. The reason holds what was heard.
- Write numbers in `expected` **as they are spoken**: "nine", not "9"; "three dollars fifty", not
  "$3.50". The judge writes them so too. An `expected` with figures is invalid.
- If something can be said or written in two ways, give both answers: "at nine thirty" and "at half past
  nine", "do not" and "don't", "a.m." and "am".
- Nothing said, or no file returned, scores 0. Several recordings are taken in order as one text.
- The default threshold is 1, because one word can turn the meaning around: without "not", "Take one
  tablet after breakfast and do not drive for four hours" still scores 0.92. If your recordings are noisy or hold many names, set it lower.

The value mixes errors of the speech with hearing errors of the judge. To see the judge's share, score
recordings that you know are right. We tried it with `gemini-3.5-flash-lite` on sentences of one
synthetic English voice, half of them right and half with one wrong, missing or repeated word (or a
few). The prompt was changed after a first try on twelve of them, so those prove little. On twelve new
ones it was right eleven times: all six good recordings passed, and one error of six was missed, where
the voice said "last" and the judge wrote "lasts". A judge may correct a small slip although it is told
not to. It is not validated against human labels and says nothing about how the voice sounds.

## image_text

Is the text drawn in a generated image right: a sign, a label, a price? Your app returns the image
under `attachments`; `expected` holds the text it should show. The judge (it must accept images)
only transcribes, in one call, and is shown neither the input nor `expected`, so it cannot copy
them. Code compares.

```yaml
metrics:
  - kind: image_text
    provider: gemini:<model>
```

- The value is 1 - character error rate against `expected`, not below 0. Every run of whole words
  is compared, also across lines and signs, and the best match counts.
  With several `expected` answers the closest one counts.
- Other text in the image does not lower the value; the reason names it. So "NOT OPEN" passes for
  "OPEN". In a language written without spaces, text that the judge joins to the sign does count. So does punctuation that
  touches a word: "OPEN!" is not "OPEN".
- Punctuation and symbols **count**, unlike in `character_accuracy`: "$3.50" is not "$350", and
  "-5" is not "5". Case, whitespace, the shape of quotes and dashes and other Unicode compatibility
  forms (NFKC) do not, and I, İ, i and ı are one letter.
- No file returned, or no text found, scores 0. Files without an image among them are invalid, as
  are more than 50 pieces or 2,000 characters.
- The default threshold is 1.

The value mixes errors of the image with reading errors of the judge: a judge may misread a letter,
or silently correct a misspelt word although it is told not to. It is not validated against human
labels.

## image_size

Has every image the app returns the wanted size and shape? No judge.

```yaml
metrics:
  - kind: image_size
    min_width: 1024
    aspect_ratio: "16:9"   # in quotes: YAML reads a bare 16:9 as a number
    tolerance: 0.02        # relative, the default
```

Give at least one of `min_width`, `min_height` and `aspect_ratio`. Width and height are read from
the header of a PNG, JPEG, GIF or WebP file; an EXIF orientation is ignored. 1 if all images meet
all requirements, else 0, and the reason names each file that does not, with its size. No file
returned scores 0. An unknown format, a damaged header, a remote file, or a file that changed since
it was recorded is invalid. The picture itself is not decoded, so a cut-off file with a whole header
is measured. It says nothing about whether the picture is good.

## audio_quality

Is a generated recording cut off, mostly silent or clipped? No judge. PCM WAV files only (8, 16, 24
or 32 bit, any number of channels up to 64); other formats are invalid.

```yaml
metrics:
  - kind: audio_quality
    max_silence: 1.5      # longest silent stretch in seconds, start and end included
    max_clipping: 0.001   # share of samples at full scale
    min_duration: 1       # seconds
    max_duration: 30
```

Give at least one of these four; the others are off. Silence is measured in windows of 20 ms: a
window is silent if its level is under `silence_db` (default -50 dBFS) on every channel. 1 if every
recording is within all limits, else 0; the reason gives the measured numbers. No file returned, or
a recording without samples, scores 0. A file that holds less than its header says is measured as
far as it goes. It says nothing about how natural the speech sounds or whether the words are right.

## video_format

Is a generated video long enough, the wanted size and frame rate, with or without sound? No judge.
Needs PyAV: `pip install "judgeleague[video]"`.

```yaml
metrics:
  - kind: video_format
    min_duration: 4       # seconds
    max_duration: 6
    min_width: 1280       # as shown, after rotation
    min_frame_rate: 24    # average over the file's timestamps
    sound: true           # an audio track; false: none
```

The limits are `min_` and `max_` of `duration`, `width`, `height` and `frame_rate`, and `sound`.
All are optional: without any, it checks that the video decodes. 1 if every video is within all
limits, else 0; the reason gives the measured numbers. No file returned, or a video without
frames, scores 0. Attachments without a video among them, a file that is not a readable
video, is remote or changed since it was recorded are invalid. A file that was cut off (MKV, WebM) is
measured as far as it goes. A silent audio track counts as `sound`. It
says nothing about what the video shows.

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
| `image_text`, `speech_accuracy` | wrong_case (the files of a case that expects another text) |
| `requirements` | wrong_case (the files or the text of a case with other questions) |
| `image_size`, `audio_quality` | none: they use no judge |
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

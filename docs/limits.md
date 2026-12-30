# What it does not do

Read this before you rely on a number.

- **It measures; it does not certify safety.** Zero violations in a test set is not "safe".
- **Images: early metrics.** `image_faithfulness` asks whether the answer matches the picture.
  It has been tried only on six simple drawings (`gemini-3.5-flash-lite`, all as expected).
  For images your app *produces*, `requirements` and `image_text` were tried on a few drawings only;
  nothing measures how good a picture looks.
- **Sound: two early metrics.** `audio_faithfulness` was tried on four answers about two synthetic
  recordings. For speech your app *produces*, `audio_quality` finds silence, clipping and a
  wrong length; `speech_accuracy` checks the words (tried on
  recordings of one synthetic voice: 11 of 12 right); nothing measures the voice or the tone.
- **Video: by frames only.** A judge sees still frames (`video_frames` takes them out of a file);
  what happens between them, and the sound, is not judged. `video_format` checks length, size, frame
  rate and sound track, not what is shown. `image_faithfulness` got 22 of 24 statements right on two
  drawn clips; real footage has not been tried.
- **No robot metrics.**
- **Two metrics have been compared with people**, each on 150 answers. `faithfulness` with `gemini-3.5-flash-lite` caught
  64 of 75 answers with an unsupported passage and wrongly flagged 16 of 75 good ones
  ([how it was measured](metrics.md#compared-with-people)).
  This is at its default threshold of 1; at 0.5 it caught 6. `correctness` passed 69 of 75 right
  answers and caught 66 of 75 wrong ones ([details](metrics.md#correctness)). No other judge metric
  has been checked.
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

## How the judge prompts were tried

The built-in judge prompts were tried on two Gemini models in December 2026, with 15 hand-made
cases: `gemini-3.5-flash-lite` judged all 15 as expected, `gemini-3.1-flash-lite` 13 (one wrong
judgement, one rate-limit error). `step_relevance` and `knowledge_retention` were tried on ten more
cases, all judged as expected by `gemini-3.5-flash-lite`. This shows that the calls work; it does not measure how
accurate a judge is.

## When another tool fits better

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

# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
semantic versioning; while the version is 0.x, a public name is removed only after one minor
release with a `DeprecationWarning`.

## [Unreleased]

## [0.4.0] - 2027-01-01

**Upgrading from 0.3.0:** baseline files still work. A CI job can turn red where nothing, or too
little, was measured or compared before; the message names the cause. Fix that cause, check the
scores, then write a new baseline with `judgeleague run --save-baseline` (without `--compare-to`)
or `pytest --judgeleague-update-baseline`. If you import files with a `case_id` column but no `id`
or `input`, make their baselines again. The first run warns that `eval.lock` was written by 0.3.0;
accept it with `judgeleague run --update-lock`.

### Changed

- **Breaking:** `assert_eval` now fails when its `baseline` file exists and not one case can be
  compared with it: no metric or no case is in both, or no shared case has a valid score in both.
  Before, it only warned, so a test passed with every answer wrong. Give each test its own
  baseline file; if you changed the cases or metrics on purpose, check the scores, then run
  `pytest --judgeleague-update-baseline`.
- **Breaking:** `judgeleague run --compare-to` now ends with exit code 3 when nothing could be
  compared (no case was scored in both runs), so a green CI can turn red. Before, it ended with 0
  even with every answer wrong; `compare` and `audit --compare-to` already ended with 3. Check the
  scores, then write a new baseline with `judgeleague run --save-baseline`, without `--compare-to`:
  with it, no file is written in this case.
- **Breaking:** `judgeleague compare` and `judgeleague report` now end with exit code 3 when over
  10% of a metric's scores are invalid or missing, as `run` does: before, they ended with 0 even
  when nearly every app call had failed. `compare` checks the metrics that both runs have, on both
  sides. A proven failure still ends with 1. What is printed on stdout is the same; the reason is
  on stderr. Fix the cause and run again; for a baseline, write a new one.
- **Breaking:** a baseline, or older results, with over 10% invalid scores in a compared metric is
  no longer accepted in silence: `run --compare-to` and `audit --compare-to` end with exit code 3,
  `assert_eval` fails, and `--save-baseline` with `--compare-to` writes nothing. A proven
  regression is still reported, with exit code 1. Fix the cause and write a new baseline: `run
  --save-baseline` without `--compare-to`, or `pytest --judgeleague-update-baseline`.
- `assert_eval` warns when only some cases are compared, when a metric of the baseline was not run,
  when a shared metric could not be compared, and when `--judgeleague-update-baseline` writes one
  baseline file twice.
- `judgeleague run --save-baseline` writes no file when a metric could not be measured (over 10%
  of its scores are invalid), so it no longer replaces a good baseline with one that says nothing.
  Fix the cause, or remove a metric that cannot work. `save_baseline()` in Python is unchanged.

### Fixed

- Imported results with a `case_id` column and neither `id` nor `input` were paired by row
  number, so the same results in another row order showed wrong changes, without a warning.
  `case_id` is now the id there, and rows that share one count as repeats of one case. An empty
  `case_id` cell in such a file is now an error. A baseline
  that 0.3.0 saved from such a file must be made again: its ids are row numbers, so
  `judgeleague compare` ends with exit code 3, Python warns that no case id is present in both
  runs, and `assert_eval` fails.
- A comparison in which a run's cases are numbered by row position now warns about it.

## [0.3.0] - 2026-12-30

### Changed

- **Breaking:** `faithfulness`, `image_faithfulness` and `audio_faithfulness` now pass at 1, not at
  0.5: one unsupported statement fails the answer. At 0.5, 69 of 75 wrong answers of RAGTruth
  passed. Pass rates, critical violations, lists of cases that got worse and exit codes can change,
  also for stored runs that you read again; "better" and "worse" do not. The agreement with
  your labels, and with it the trust verdict of a judge, can change too. To get the old behaviour,
  set `threshold: 0.5` on the metric or `pass_threshold={"faithfulness": 0.5}`.
- A `pass_threshold` outside 0 to 1 is refused at once.
- `pass_threshold` defaults to `None`: every metric uses its own default. A number still applies to
  all metrics.

### Added

- Reports, comparisons, pass rates and metric tests have a `threshold` field, in JSON too.
- `character_accuracy`: 1 - character error rate, for text in languages written without spaces,
  such as Japanese, Chinese and Thai; no judge needed.
- `requirements`: fixed yes/no questions of each test case ("Is there exactly one ball?"), answered
  by a judge that sees only the output: the generated files or the text. A comparison warns when the
  questions of a case have changed. Not validated against human labels.
- `tests/live/evouna.py`: how often `correctness` agrees with people on 150 short answers of EVOUNA
  (kappa 0.80; `contains` 0.69).
- `image_text`: is the text drawn in a generated image right? A judge copies the text without seeing
  what was expected, and code compares. Not validated against human labels.
- Frames of a video: an image attachment can have a time (`at`), and `image_faithfulness`,
  `requirements` and `image_text` judge the frames as one video. The prompt file of
  `image_faithfulness` changed for this, so an upgrade reports judge drift once for it. Requests about still images are the same. If you pin
  `prompt_sha256`, update it; before `judgeleague check` on an older run, use `judgeleague rejudge`.
- A comparison warns when a case with the same id has different attachments.
- `video_frames()` takes PNG frames with their time out of a video file, and `video_format` checks
  the length, size, frame rate and sound track of generated videos. Both need the new extra:
  `pip install "judgeleague[video]"`.
- `judgeleague questions` and `draft_questions()`: a model drafts the questions for `requirements` once,
  into a new dataset file for you to review.
- `speech_accuracy`: does a generated recording say the expected words? A judge writes down what it hears
  without seeing what was expected, and code compares. Not validated against human labels.
- `image_size` and `audio_quality`: size and shape of generated images; silence, clipping and length
  of generated WAV files. No judge model.
- `judgeleague label` handles images and recordings: the CSV lists the files of each row, and a page
  next to it shows the pictures and plays the sound. Label files of text runs are unchanged.

### Fixed

- An app that wrote every image or recording to the same file name could have one case judged on
  the file of another, without a sign of it. The content of a returned file is now recorded: one
  that changed later gives an invalid score, and `serve` does not show it. (Runs stored by earlier
  versions have no such record.) The judge is asked once more about files in its cache. Apps running at the same
  time can still overwrite a file before it is recorded, so a run warns when outputs share a file
  name.

## [0.2.0] - 2026-12-29

### Added

- `judgeleague serve`: browse the stored runs and compare two of them in a browser. It listens on
  this machine only and changes nothing. The owl gives the verdict on the newest run; below it are
  the scores with their 95% intervals and every case. Images and recordings are shown and played.
- `image_faithfulness`: the share of the output's statements that the input images support. Not
  validated against human labels.
- `audio_faithfulness`: the same for recordings. Not validated against human labels.
- `word_accuracy`: 1 - word error rate, for transcripts; no judge needed.
- `requests_per_minute` for providers, to stay below a quota. The wait that Gemini names in a
  rate-limit error is respected.
- `step_efficiency`: the share of the tool calls that do not repeat an earlier call; no judge
  needed. `ignore` names tools whose repeats are fine.
- `step_relevance`: the share of the recorded steps that the judge finds useful towards the user's
  goal. Not validated against human labels.
- `knowledge_retention`: whether the output respects what the user said earlier in the
  conversation. Not validated against human labels.
- `judgeleague check` has three new kinds of damage: `repeated_calls`, `unrelated_steps` and
  `asks_again`.
- `tests/live/ragtruth.py`: how often `faithfulness` agrees with people on 150 answers of RAGTruth.
- Examples with text, images and sound in `examples/multimodal`.

### Fixed

- An app made of `provider` and `prompt` now sends the images and recordings attached to the case.
  Before, the model got only the text, without a warning.
- When a metric could not be measured, `run` now names the first reason, such as a missing file.
- A clear improvement in which single cases got worse is reported as `IMPROVED`, not `NOT PROVEN`.
- `report --labels` and `calibrate` compare your labels with the judge at the metric's `threshold`.
  Before, they always used 0.5, so a judge of a share, such as `faithfulness`, could look useless.

## [0.1.1] - 2026-12-27

### Removed

- Removed without a deprecation period, a day after 0.1.0: the Turkish (`lang: tr`) judge, generation and damage texts. Judge prompts are English; `lang`
  stays for prompts in other languages. The fixed judge drift questions are now all English, so
  the first run after upgrading may report judge drift.

## [0.1.0] - 2026-12-27

The first release.

### Added

- `evaluate()` runs an app on a dataset, repeats each case, scores the answers, stores the run
  and can resume it or stop at a cost limit.
- Datasets from JSONL, CSV and YAML.
- Metrics without a model: exact, contains, regex, JSON Schema, edit similarity and tool-call
  correctness. Metrics with a judge model: correctness and rubric, with English and Turkish
  prompts (Turkish not yet validated). Custom metrics with `@metric`.
- Judge metrics for RAG (faithfulness, context precision, context recall, answer relevance),
  agents (task completion) and safety (toxicity: 1 means not toxic), with `docs/metrics.md`.
- Providers for OpenAI-compatible APIs (OpenAI, Gemini, Ollama, vLLM, OpenRouter) and Anthropic.
- A trust report for every metric: confidence interval over test cases, invalid scores, judge
  agreement with human labels (Python API), critical violations with an upper bound, a verdict.
- Paired comparison of two runs with Holm correction, and committable baseline files.
- `eval.lock` to notice a changed dataset, metric or judge, with an optional canary check.
- Commands: `judgeleague run`, `compare`, `plan` and `clean`; `judgeleague.yaml`; `--json` output.
- pytest plugin with `assert_eval()`.
- `judgeleague audit`: the trust report for a results file of any tool (CSV, JSONL, JSON, Ragas,
  DeepEval), with human labels, comparison of two files and `--rejudge`. In Python:
  `load_results()` and `rejudge()`.
- `judgeleague synth` and `generate_testset()`: a test set written by a model from `.txt` and
  `.md` documents, with quotes checked in code (English and Turkish prompts).
- `audit` and `load_results()` read exported Langfuse observations and scores and Phoenix spans
  and annotations: one trace is one sample.
- Human labels: `judgeleague label`, `report` and `calibrate` (`sample_for_labeling()`,
  `write_labels_file()`, `read_labels()`, `calibrate()`), a score corrected with a random labelled
  sample, and bias hints for output length and a judge of the app's own vendor family.
  `label --delimiter ";"` for spreadsheets that need it.
- `judgeleague check` and `check_metric()`: damage outputs a metric scored as good (including an
  instruction to the judge) and report how many it catches, in `trust_report(..., checks=...)` too.
- `judgeleague rejudge`: score a stored run again with the metrics of the configuration.
- HTML report in one file: `judgeleague view`, `--html` on `run` and `compare`, `to_html()` and
  `save_html()`. No server, no external request; `--no-outputs` makes a shareable version.
- `to_text()` and `to_json()` accept the results of `check_metric()`.
- Imported traces that a metric never scored are reported as coverage ("scored on 2 of 3
  traces"), not as invalid scores, and do not cause exit code 3 (`TrustReport.n_unscored`).
- A case without an id of its own is shown with the start of its input in the worse and better
  lists, the HTML report and the pytest failure message.
- `Completion` is part of the public API, for custom providers.
- Documentation: index, quickstart, extending, security and migrating pages; what the library
  does not do.

### Security

- The patterns of a JSON schema (`pattern`, `patternProperties`, `additionalProperties`) run with
  a time limit, so an output cannot hang a run. A schema that combines `patternProperties` with
  `unevaluatedProperties` is refused. A nested `$schema` no longer changes the dialect.

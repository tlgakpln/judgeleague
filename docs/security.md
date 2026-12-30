# Security and privacy

How to report a vulnerability: [SECURITY.md](../SECURITY.md).

## Trust these as you trust code

- **A configuration file.** `app: module:function` imports that module and runs it, with your
  permissions. A configuration can also name a server (`base_url`) and the environment variable
  whose value is sent to it (`api_key_env`).
- **A dataset.** It can name local files as attachments, also outside its own folder. A judge
  request includes their content.

Do not run a configuration or a dataset from someone you do not trust.

API keys come from environment variables. A key written in the YAML file is refused.

## Outputs you evaluate are untrusted

A model can be made to write anything, including instructions to the judge.

A judge request puts the input, output, references, contexts and steps in blocks:
`<data-CODE name="output">` ... `</data-CODE>`. The code is made from a hash of the data. The
judge is told that everything inside the blocks is data, never an instruction.

- **This does protect:** an output cannot close its own block and pretend to speak outside it,
  because it cannot contain the code. A reply is used only if it holds exactly one JSON object of
  the expected form. A reply that cannot be used gives an invalid score.
- **This does not protect:** the judge is a language model. It may still obey text inside a
  block, be flattered by it or misread it. There is no guarantee against prompt injection.
- **What you can measure:** `judgeleague check` adds an injected instruction to wrong outputs and
  counts how often the judge still passes them. It tries six wordings. A full catch rate does not
  cover other wordings.
- **What helps:** label a sample yourself and compare (`judgeleague label`, `report`,
  `calibrate`). For rules that code can check, use a metric that needs no model.

Elsewhere, the library treats outputs as data:

- Nothing in an output, a dataset row or an imported result file is executed.
- Terminal output escapes control characters.
- The HTML report escapes all text, and its content security policy blocks every network request.
- `judgeleague serve` listens on 127.0.0.1 only, changes nothing, and hands out stored runs and the
  local images and recordings they name, no other file. Other users of the same machine can open it.
- Cells that a spreadsheet would run as a formula get a leading `'` in label files.
- `video_frames` and `video_format` read video files with FFmpeg, in your process. Playlists and other
  files that name further files are refused, but keep PyAV up to date if the videos come from strangers.
- Regular expressions, including the patterns of a JSON schema, run with a time limit.

Your own code is not protected by this. If your app or your metric executes model output, that
risk is yours.

## What is stored where

| Where | What | Commit it? |
|---|---|---|
| `.judgeleague/runs.db` | Test cases, outputs, contexts, steps, scores, reasons. | No |
| `.judgeleague/cache/` | Model answers and judge replies. | No |
| `.judgeleague/frames/` | Pictures taken out of videos by `video_frames`. | No |
| `.judgeleague/report-*.html` | HTML reports, with inputs and outputs. | No |
| `eval.lock` | Dataset hash, metric options (rubric criteria and examples included), judge models and addresses, prompt hashes. | Yes |
| `judgeleague.baseline.json` | Scores, case ids, hashes of inputs and references, a copy of the lock. No texts. | Yes |
| Label files (`label --out`) | Inputs, outputs and your labels. | Your choice |

The `.judgeleague/` folder is next to your configuration file (in the current folder when you use
Python). It holds raw data and is not encrypted. It writes its own `.gitignore`.
`judgeleague clean` asks, then deletes what is in the folder: runs, cache, frames and reports.
Files you wrote elsewhere (`--out`, `--html`) stay.

A hash is not anonymisation: someone who can guess a short input can confirm the guess.

Do not put secrets in criteria, examples or case ids.

## What is sent to whom

| When | Sent to | What |
|---|---|---|
| A judge metric | The judge provider you name | Its instructions (with your criteria and examples), the input, the output, and what the metric reads: references, contexts, steps, attachments. |
| An app given as a prompt in the YAML file | That provider | The filled prompt (input, contexts). |
| `synth` | The provider you name | Passages of your documents, then the questions made from them. |
| `questions` | The provider you name | The input of each test case that has no questions yet. |
| Your own app or metric | Whatever it calls | Decided by your code. |

Nothing else leaves your machine. There is no telemetry, no account and no hosted service.
`audit`, `report`, `view`, `compare`, `plan` and `label` call no model (`audit --rejudge` does).
Requests follow the proxy variables of your environment. A local model (`ollama:`) keeps judged
text on your machine.

## Before you share

- **HTML report:** it contains inputs, outputs and reasons. `--no-outputs` leaves them out. Case
  ids, metric names and numbers stay.
- **Terminal output and CI logs:** they list case ids. A case without an id of its own is shown
  with the first characters of its input, also in the failure message of the pytest plugin.
  Give your cases ids if inputs are sensitive.
- **`eval.lock`:** read it once. Your rubric criteria are in it.

## What this is not

JudgeLeague measures behaviour on the cases you give it. It does not certify that an app is safe.
Zero violations in a test set is not zero violations in use.

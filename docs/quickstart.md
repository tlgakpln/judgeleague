# Quickstart

About five minutes. No API key, and nothing leaves your machine.

## 1. Install

Python 3.11 or newer.

```bash
pip install judgeleague
```

The examples are in the repository:

```bash
git clone https://github.com/tlgakpln/judgeleague
cd judgeleague
```

Check it with `judgeleague --version`.

## 2. Measure the app you have

The example is a support bot with canned answers (`shop_bot.py`) and 30 questions
(`dataset.jsonl`). The questions and answers are synthetic. `judgeleague.yaml` says that every
answer must contain an expected fact.

```bash
cd examples/quickstart
judgeleague run --save-baseline
```

Near the end of the output:

```text
Trust in the numbers: 1 suspect.
One run cannot show whether something broke; compare two runs for that.

metric                  verdict     mean          95% interval    n      invalid  kappa (low)
fact                    suspect     0.93          0.78 .. 0.99    30     0        no judge

fact: suspect
  - interval is +/-0.105, wider than +/-0.100; about 32 cases needed (have 30)
```

Read it as: 93% of the answers passed. With 30 cases the true rate may be anywhere from 78% to
99%. `suspect` says that this is wide.

`--save-baseline` wrote two files to commit: `judgeleague.baseline.json` (scores, no texts) and
`eval.lock` (what was measured and how).

## 3. Change the app

`BOT_CHANGE` imitates a new release. `concise` cuts every answer to its first sentence:

```bash
BOT_CHANGE=concise judgeleague run --compare-to judgeleague.baseline.json
```

PowerShell: `$env:BOT_CHANGE = "concise"`, then the command without the prefix, then
`Remove-Item Env:BOT_CHANGE`.

```text
BROKE: fact got worse by 0.47; chance does not explain it.
```

The exit code is 1, so a CI job fails.

`friendly` is a small rewording:

```bash
BOT_CHANGE=friendly judgeleague run --compare-to judgeleague.baseline.json
```

```text
NOT PROVEN: 2 case(s) got worse, but this could be chance.
'No difference found' does not mean the runs are the same.
```

```text
fact: 2 case(s) worse, 1 better, 27 unchanged
  worse: q01 (1/1 -> 0/1), q02 (1/1 -> 0/1)
  better: q29 (0/1 -> 1/1)
  no difference found; cases needed to detect 0.10: about 78 (have 30)
```

The exit code is 0. Two answers did get worse, and they are listed. The numbers are too few to
say that the release is worse.

## 4. Look closer

```bash
judgeleague view last --compare-to judgeleague.baseline.json   # one HTML file
judgeleague check last                                         # does the metric notice damage?
judgeleague plan --detect 0.1                                  # how many cases for a 0.1 change?
```

`last` means the newest stored run. Runs are stored in `.judgeleague/` in this folder.
`judgeleague clean` removes them.

## 5. The same in pytest

`test_shop_bot.py` in the same folder:

```bash
pytest
BOT_CHANGE=concise pytest      # fails: WORSE THAN BASELINE
```

It also fails when not one case can be compared with its baseline file. In your own tests give every
`assert_eval`, and every `parametrize` case, its own baseline file;
`pytest --judgeleague-update-baseline` writes it.

## Next

- Your own app and dataset: [configuration reference](configuration.md)
- Judges, RAG and agent metrics: [metrics](metrics.md)
- You already have scores from another tool: [migrating](migrating.md)
- What the intervals mean: [statistics](statistics.md)

# Quickstart

No API key and no network: `shop_bot.py` is a support bot with canned answers that stands in for
your app. `BOT_CHANGE` imitates a new release of it.

| `BOT_CHANGE` | What happens to the app | Result against the baseline |
|---|---|---|
| unset | today's version | no regression |
| `friendly` | warmer wording, two facts lost, one added | inconclusive: could be chance |
| `concise` | every answer cut to its first sentence | proven regression, exit code 1 |

Run these in this folder:

```bash
judgeleague run --save-baseline
BOT_CHANGE=concise judgeleague run --compare-to judgeleague.baseline.json
BOT_CHANGE=friendly judgeleague run --compare-to judgeleague.baseline.json
```

PowerShell:

```powershell
judgeleague run --save-baseline
$env:BOT_CHANGE = "concise"
judgeleague run --compare-to judgeleague.baseline.json
Remove-Item Env:BOT_CHANGE
```

The same as a pytest test (install pytest first):

```bash
pytest
BOT_CHANGE=concise pytest
```

Files: `dataset.jsonl` (30 questions), `shop_bot.py` (the app), `judgeleague.yaml`,
`test_shop_bot.py`. To try your own app, change `app:` and the dataset.

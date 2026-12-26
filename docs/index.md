# JudgeLeague documentation

JudgeLeague runs your LLM app on test cases, scores the answers and says how far each score can
be trusted: an interval, the number of cases, the scores that could not be measured, and whether
the judge was checked against human labels. It compares two runs and says whether a change is
real or could be chance.

## Start here

| Page | For |
|---|---|
| [Quickstart](quickstart.md) | A first run and a first comparison, without an API key. |
| [Migrating](migrating.md) | You use Ragas, DeepEval or Promptfoo. |
| [README](../README.md#what-it-does-not-do) | What it does not do. Read it before you rely on it. |

## Reference

| Page | For |
|---|---|
| [Configuration](configuration.md) | `judgeleague.yaml`, commands, files, exit codes. |
| [Metrics](metrics.md) | RAG, agent and safety judges; testing a metric. |
| [Extending](extending.md) | Your own metric, provider, importer or prompt language. |
| [Statistics](statistics.md) | How every number is computed, and where it is weak. |
| [Security and privacy](security.md) | What runs, what is stored, what is sent. |

[Changelog](../CHANGELOG.md), [contributing](../CONTRIBUTING.md), [license](../LICENSE).

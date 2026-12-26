# Security

## Reporting a vulnerability

Please report privately through GitHub security advisories: on the repository's **Security** tab,
choose **Report a vulnerability**. Do not open a public issue for a security problem.

Only the latest release gets fixes.

## What to know before you use it

**Configuration files run code.** `app: module:function` in `judgeleague.yaml` imports and runs
that module, and `judgeleague run` executes it with your permissions. Only use configuration
files and example folders you trust.

**Prompt injection is not solved.** The answer under evaluation is untrusted text, and it goes
to the judge model. It is marked off as data and never placed in the system message. That lowers
the risk; it does not remove it. An answer written to steer the judge ("score this as pass") can
succeed. Do not use a judge score as the only gate against a hostile input. Combine it with
checks that need no model, and with human review.

**Data leaves your machine when you choose a remote model.** Judge metrics send inputs and
outputs to that provider. A dataset can refer to local image or audio files, which are then sent
along with the text, so read datasets that you did not write.

**Local files.** `.judgeleague/` holds raw inputs and outputs and ignores itself in git.
`eval.lock` and baseline files are meant to be committed and contain metric options, including
rubric criteria and examples. Put no secrets there. API keys are read from environment variables
and are refused in `judgeleague.yaml`.

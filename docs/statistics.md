# How the numbers are computed

All intervals are 95% unless a correction changes the level. The code is in
`src/judgeleague/trust/`.

## The unit is the test case

Repeats of one case are averaged inside that case. They are not independent observations:
counting them as separate rows makes intervals look narrower than they are. If test cases have
a `group` (for example several questions about one document), the group is the unit.

So to learn more, add test cases. More repeats only tell you how steady the app is on the
cases you already have.

## Interval of one mean

- Pass/fail scores, one run, no groups: Wilson interval with a t quantile and a correction for
  counts next to 0 and n. Exact minimum coverage over all true rates: 93.1% or more for
  n = 10 to 200.
- Other scores: a Wilson-type score interval whose variance comes from the data, shrunk towards
  the pass/fail variance, and widened to contain the t interval. Checked by simulation and exact
  computation for n = 5 to 200. Worst coverage found: 93.1%, on scores that take two values
  (n = 10 to 200). Beta-distributed scores: 95% or more.

A plain t interval was rejected: its coverage fell to 40% to 73% and it has zero width when all
scores are equal.

## Comparing two runs

Cases are paired by id. Cases that exist in only one run are listed, not used.

Decide the number of cases before you look. Checking after every few cases and stopping when the
difference looks significant raises false alarms: for pass/fail scores about 13% instead of at most 5% when looking
after every 5 pairs from 10 to 100 (simulated without a real difference, 40% of pairs differing).
If conditions drift over time, alternate the two versions instead of running all of A and then
all of B.

- Pass/fail scores, one run each: exact McNemar test with Tango's score interval. Exact
  coverage is 93% or more, except when nearly all pairs flip the same way (at n = 10, true
  difference beyond +/-0.95: 90%).
- Repeated, graded or grouped scores: a t interval with one extra pseudo-flip in each direction
  when differences tie, widened to Hall's skewness-corrected t; the p-value is the larger of
  that and a sign-flip test. Simulated at n = 10, 20, 50: worst coverage 94%, type I error at
  most 5%.
- Several metrics: Holm correction. This is why a comparison can show an interval at a level
  higher than 95%.

A verdict is `better` or `worse` only when the test rejects. Otherwise it is `inconclusive`,
and the interval is stretched to include 0 so the two never disagree.

## What "inconclusive" means

The data cannot tell a real change from chance. It does **not** mean the two runs are the same.
The output says how many cases would be needed to detect a difference of 0.1.
`judgeleague plan` answers the same question before you write the cases.

## Known weak spots

- 10 cases with extreme one-sided skew: 87% coverage.
- Every case flipping by +1 or -1 (repeated or graded data): 86% coverage.
- The pseudo-flips are only as large as the largest difference seen. A rare, large loss that
  your test cases happen to miss is not guarded against. No method sees what is not sampled.
- All coverage figures come from simulated data. Real score distributions can differ.
- Intervals describe your test cases as a sample. They say nothing about inputs unlike them.
- Latency and cost use a t interval with a sign-flip test; baseline files do not store them.

## Invalid scores

A score that could not be measured (app error, unreadable judge reply) is `invalid`, not 0.
It is counted separately. The report also shows the range if all invalid scores were 0 or 1.
Over 10% invalid makes the verdict `suspect`.

## Critical metrics

Violations are counted, not averaged. The report gives an upper bound for the true violation
rate. With 0 violations in 30 cases, that rate may still be up to 9.5%.

## Catch rate

For each kind of damage in `judgeleague check`: caught outputs / scored outputs, with the same
interval as a pass/fail mean (clustered by `group`). Invalid scores are in neither number and are
listed apart. The overall catch rate is the **mean of the rates**, not a pooled share, so a kind of
damage that fits many outputs does not weigh more. Its interval is the mean of the lower and of the
upper bounds, which is as wide as if all kinds erred together (conservative, since they use the
same cases).

A metric is at most `suspect` when the **upper** bound of one kind of damage is below 0.8; the
reason names it. Assumed damage (rubric or custom metric without named perturbations) and false
alarms are reported but do not change the verdict.

## Verdict of a metric

| Verdict | Rule |
|---|---|
| `unreliable` | Fewer than 2 cases, or the lower bound of kappa is below 0.4. |
| `suspect` | Interval half-width above 0.1, over 10% invalid, kappa lower bound below 0.6, or a proven low catch rate. |
| `unverified` | A judge metric without human labels. |
| `reliable` | None of the above. |

`reliable` is about the uncertainty of the number. It does not say the metric measures what
you care about.

## Judge agreement with human labels

Label some outputs of a run and ask for its report:

```bash
judgeleague label last --n 50 --out labels.csv     # fill the label column by hand
judgeleague report last --labels labels.csv
```

In Python: `trust_report(run, labels={"correctness": read_labels("labels.csv", run)})`.

It reports Cohen's kappa (quadratic weights for 1-5) with an interval, and how often the judge
catches passes and fails. Worst simulated coverage of the kappa interval: 93.6% (n = 10 to
100, 34 settings). Two labels, as above, only show the form. Label many more.

## Corrected score

With human labels on at least 20 cases, the report shows a corrected mean next to the raw one:
the judge's mean over all cases plus the mean difference "label minus judge" on the labelled
cases (prediction-powered inference, with the judge's weight tuned).

**It is valid only if the labelled cases are a random sample of the evaluated ones.** Labelling
the failures, or the easy rows, gives a wrong number. `judgeleague label` draws at random; label
its rows from the top without skipping.

The interval covers both which cases you happen to have and which of them were labelled. While
judge and labels hardly differ, it assumes that rare differences may still exist, so a judge that
looks perfect on 20 labels does not give a narrow interval.

Simulated coverage at 95% nominal: 94.5% or more for pass/fail labels (50 to 1000 cases, 20 to
100 labels, true rates 0.5 to 0.95), 96% for 1-5 labels, 95.7% for grouped cases. It dips to
91.5% when the true rate is 0.05 or below, or 0.98 or above, and the judge errs heavily in one
direction. On average the interval is 13% narrower than one from the labels alone; with a poor
judge or a rate near 0.5 it gains little.

## Choosing a judge

`judgeleague calibrate RUN --labels labels.csv` scores the labelled outputs with every judge
metric of `judgeleague.yaml`; the app is not called. The labelled cases are split in two halves,
with the same share of each label. The judge with the highest kappa on the first half is chosen;
its kappa, TPR and TNR come from the second, so they are not inflated by the choice. "No clear
winner" means that the chosen judge was not shown to agree better than the runner-up there.

Choosing needs 40 labelled cases, and for pass/fail at least 10 of each. With fewer, every judge
is reported and none is chosen.

The corrected score needs judge scores for all cases, so after choosing, score the run again with
that judge (`rejudge(run, [judge])` keeps the outputs and their ids, so the labels still apply).
If the same labels also picked the judge, the correction can be slightly optimistic.

## Bias hints

Both use stored data only. They are hints, not proof, and they do not change the verdict.

- **Length:** the rank correlation between output length and judge score is 0.3 or more in size,
  with p below 0.01, on at least 30 cases. With 30 or more labelled cases the human label is held
  fixed; without them, longer answers may simply be better.
- **Same family:** judge and app model are from the same vendor. Known only for models built with
  `prompt_app` (or an app that returns `metadata["model"]`) and recognisable model names;
  otherwise "not checked".

Position bias is not checked: no metric compares two answers yet.

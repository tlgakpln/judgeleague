# Audit a results file

`results.csv` is **synthetic**: `make_data.py` writes it. No model answered and no person
labelled anything. It imitates 100 answers of a sum bot (30 of them wrong), a `correctness`
judge that waves through 24 of the wrong ones, and a `human` column computed from the sums.

```console
judgeleague audit results.csv
judgeleague audit results.csv --label correctness=human
```

The first command reports a mean of 0.94 and only says that the judge was not checked. With the
labels, the verdict is `unreliable`: the judge catches every right answer (TPR 1.00) but only
one wrong answer in five (TNR 0.20), so the 0.94 says little about an app that is right 70% of
the time.

On your own file, add `--score` if the score columns are not recognised, `--compare-to
old.csv` to see whether something broke, and `--rejudge --config judgeleague.yaml` to score the
stored outputs again.

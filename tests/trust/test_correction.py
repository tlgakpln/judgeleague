"""The label-corrected mean: arithmetic, refusals and simulated coverage."""

import numpy as np
import pytest

from judgeleague.trust.correction import MIN_LABELS, corrected_bounds, corrected_mean
from judgeleague.trust.stats import score_bounds

NEEDED = 0.93


def _data(judge, human, labelled):
    scores = {f"c{i:03}": float(v) for i, v in enumerate(judge)}
    pairs = {f"c{i:03}": (float(judge[i]), float(human[i])) for i in range(labelled)}
    return scores, pairs


def test_the_judge_is_corrected_by_what_the_labels_show():
    judge = np.array([1] * 90 + [0] * 10)
    human = judge.copy()
    human[:10] = 0  # the judge passes 10 of the 40 labelled cases wrongly
    result = corrected_mean(*_data(judge, human, 40), tune=False)

    assert result.mean == pytest.approx(0.9 - 10 / 40)
    assert result.low < result.mean < result.high
    assert (result.n_labels, result.n_cases, result.method) == (40, 100, "ppi")
    tuned = corrected_mean(*_data(judge, human, 40))
    assert tuned.method == "ppi++" and 0 <= tuned.judge_weight <= 1


def test_a_perfect_looking_judge_on_few_labels_keeps_a_real_width():
    judge = np.ones(1000)
    result = corrected_mean(*_data(judge, judge, MIN_LABELS))

    assert result.mean == 1 and result.low < 0.87  # 3 in 20 failures could still be missed
    more = corrected_mean(*_data(judge, judge, 200))
    assert result.low < more.low < 1


def test_labelling_every_case_is_the_mean_of_the_labels():
    judge = np.ones(40)
    human = np.array([1] * 30 + [0] * 10)
    result = corrected_mean(*_data(judge, human, 40))

    assert result.method == "labels" and result.mean == pytest.approx(0.75)
    assert result.low < 0.62 and result.high > 0.85


def test_too_few_labels_give_no_number_and_say_why():
    judge = np.ones(100)
    result = corrected_mean(*_data(judge, judge, MIN_LABELS - 1))

    assert (result.mean, result.low, result.high) == (None, None, None)
    assert "at least 20" in result.reason
    with pytest.raises(ValueError, match="without a judge score"):
        corrected_mean({"a": 1.0}, {"b": (1.0, 1.0)})
    with pytest.raises(ValueError, match="finite"):
        corrected_mean({"a": float("nan")}, {})


@pytest.mark.parametrize("cases, labels", [(50, 20), (200, 50), (1000, 100)])
@pytest.mark.parametrize("tpr, tnr", [(0.95, 0.9), (0.9, 0.6), (1, 1)])
def test_binary_coverage(cases, labels, tpr, tnr):
    rng = np.random.default_rng(cases)
    for rate in (0.5, 0.8, 0.95):
        human = (rng.random((4000, cases)) < rate).astype(float)
        draw = rng.random((4000, cases))
        judge = np.where(human == 1, draw < tpr, draw >= tnr).astype(float)
        _, low, high, _ = corrected_bounds(judge, judge[:, :labels], human[:, :labels])
        assert np.mean((low <= rate + 1e-9) & (high >= rate - 1e-9)) >= NEEDED, rate
        if labels >= 50 and tnr >= 0.9:  # a good judge makes it narrower than the labels alone
            alone = score_bounds(human[:, :labels].mean(1), labels, 2.0)
            assert np.mean(high - low) < np.mean(alone[1] - alone[0])


def test_graded_coverage():
    rng = np.random.default_rng(5)
    shares = [0.02, 0.03, 0.1, 0.25, 0.6]
    truth = np.dot(shares, np.arange(5) / 4)
    human = rng.choice(5, (4000, 500), p=shares)
    judge = np.clip(human + (rng.random((4000, 500)) < 0.3), 0, 4) / 4  # a lenient judge
    _, low, high, _ = corrected_bounds(judge, judge[:, :50], human[:, :50] / 4)

    assert np.mean((low <= truth) & (high >= truth)) >= NEEDED


def test_grouped_coverage():
    rng = np.random.default_rng(3)
    ids = [str(i) for i in range(120)]
    groups = {i: f"g{int(i) // 4}" for i in ids}
    hits = 0
    for _ in range(400):
        level = np.repeat(rng.beta(4, 1, 30), 4)
        human = (rng.random(120) < level).astype(float)
        judge = np.where(human == 1, rng.random(120) < 0.95, rng.random(120) < 0.2).astype(float)
        picked = {ids[i]: (judge[i], human[i]) for i in rng.choice(120, 40, replace=False)}
        result = corrected_mean(dict(zip(ids, judge, strict=True)), picked, groups)
        hits += result.low <= 0.8 <= result.high

    assert hits / 400 >= NEEDED

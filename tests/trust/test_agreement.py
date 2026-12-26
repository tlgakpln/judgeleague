"""Kappa, TPR and TNR."""

import numpy as np
import pytest

from judgeleague.trust.agreement import agreement


def labels(table, values):
    pairs = [
        (values[i], values[j])
        for i, row in enumerate(table)
        for j, c in enumerate(row)
        for _ in range(c)
    ]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def test_binary_kappa_matches_statsmodels():
    judge, human = labels([[20, 5], [3, 12]], [0, 1])
    result = agreement(judge, human)
    assert result.kappa == pytest.approx(0.5844155844155845)  # statsmodels 0.15 cohens_kappa
    # its asymptotic interval (std 0.1302): 0.329..0.840; ours must be at least as wide
    assert result.low < 0.329 and result.high > 0.839
    assert result.tpr.mean == pytest.approx(12 / 17) and result.tnr.mean == pytest.approx(20 / 23)
    assert result.tpr.method == "wilson" and result.tpr.low < 12 / 17 < result.tpr.high


def test_ordinal_quadratic_kappa_matches_statsmodels():
    table = [[5, 2, 0, 0, 0], [1, 6, 2, 0, 0], [0, 2, 7, 1, 0], [0, 0, 2, 8, 2], [0, 0, 0, 3, 9]]
    result = agreement(*labels(table, [1, 2, 3, 4, 5]), scale="ordinal")
    assert result.kappa == pytest.approx(0.9170170391679575)  # cohens_kappa(wt="fc")
    assert result.low < result.kappa - 0.04 and result.tpr is None


def test_perfect_agreement_keeps_a_width():
    result = agreement([0, 1] * 10, [0, 1] * 10)
    assert result.kappa == 1 and result.high == 1 and 0.4 < result.low < 0.9


@pytest.mark.parametrize("judge", [[1] * 10, [0, 1] * 5])
def test_constant_human_labels_are_not_measurable(judge):
    result = agreement(judge, [1] * 10)
    assert (result.kappa, result.low, result.high, result.tnr) == (None, None, None, None)
    assert "same" in result.reason and result.tpr is not None


def test_judge_that_always_passes_scores_zero():
    result = agreement([1] * 20, [0, 1] * 10)
    assert result.kappa == pytest.approx(0) and result.low < 0 < result.high
    assert (result.tpr.mean, result.tnr.mean) == (1, 0)


def test_too_little_data_groups_and_bad_labels():
    assert agreement([1], [0]).kappa is None and agreement([], []).reason
    judge, human = [0, 1] * 20, [0, 1] * 19 + [1, 0]
    groups = [f"g{i // 4}" for i in range(40)]
    assert agreement(judge, human, groups=groups).n_units == 10
    for bad in ([0.5], [2], [float("nan")]):
        with pytest.raises(ValueError):
            agreement(bad, [1])
    with pytest.raises(ValueError):
        agreement([1, 0], [1])


@pytest.mark.parametrize("n", [20, 50])
def test_kappa_coverage(n):
    rng = np.random.default_rng(n)
    for joint in ([[0.45, 0.025], [0.05, 0.475]], [[0.18, 0.02], [0.08, 0.72]]):
        joint = np.array(joint)
        judge_share, human_share = joint.sum(1), joint.sum(0)
        chance = judge_share[0] * human_share[1] + judge_share[1] * human_share[0]
        truth = 1 - (joint[0, 1] + joint[1, 0]) / chance
        hits = total = 0
        for cells in rng.choice(4, (2000, n), p=joint.ravel()):
            result = agreement((cells // 2).tolist(), (cells % 2).tolist())
            if result.kappa is not None:
                total += 1
                hits += result.low <= truth <= result.high
        assert hits / total >= 0.93, (n, joint, hits / total)

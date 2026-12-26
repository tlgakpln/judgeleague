"""Distribution functions against scipy 1.18.1 reference values."""

import pytest

from judgeleague.trust.dist import beta_cdf, beta_upper, binom_cdf, poisson_lower, t_quantile


def test_t_quantile():
    ref = {1: 12.706204736174694, 9: 2.262157162798205, 49: 2.0095752371292392}
    for df, value in ref.items():
        assert t_quantile(0.05, df) == pytest.approx(value, rel=1e-10)
    assert t_quantile(0.005, 19) == pytest.approx(3.1737245307923256, rel=1e-10)


def test_beta_and_binomial():
    assert beta_cdf(0.3, 2.5, 7) == pytest.approx(0.6412224629717214, rel=1e-10)
    assert beta_cdf(0.97, 400, 12) == pytest.approx(0.42216967096037883, rel=1e-9)
    assert binom_cdf(-1, 5, 0.5) == 0 and binom_cdf(5, 5, 0.5) == 1
    assert binom_cdf(2, 5, 0.5) == pytest.approx(0.5)


@pytest.mark.parametrize(
    "k, n, upper",  # scipy binomtest(k, n).proportion_ci(0.90).high = one-sided 95%
    [(0, 20, 0.13910834066826522), (3, 100, 0.07571079374983006), (1, 10, 0.3941633024365047)],
)
def test_clopper_pearson_upper(k, n, upper):
    assert beta_upper(k, n, 0.95) == pytest.approx(upper, rel=1e-9)


def test_poisson_lower_matches_brown_cai_dasgupta_constants():
    for k, chi2 in ((1, 0.102587), (2, 0.710721), (3, 1.635383)):
        assert poisson_lower(k, 0.05) == pytest.approx(chi2 / 2, rel=1e-5)

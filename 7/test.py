import numpy as np
from numpy.testing import assert_equal, assert_raises
from scipy.stats import binom

from quantile_ci import quantile_ci


def test_normal():
    """При n=100 и q=0.5 границы рангов до округления равны 40.2 и 59.8."""
    assert_equal(quantile_ci(range(100, 0, -1), 0.5, "normal"), [41, 60])
    assert_equal(quantile_ci([7] * 20, 0.5, "normal"), [7, 7])


def test_exact_tails():
    """Проверить оба хвоста и невозможность сдвинуть границы внутрь."""
    n = 100
    for q in (0.1, 0.5, 0.75):
        count = binom(n, q)
        low, high = quantile_ci(range(n, 0, -1), q, "exact", confidence=0.9)
        assert count.cdf(low - 1) <= 0.05 < count.cdf(low)
        assert count.sf(high - 1) <= 0.05 < count.sf(high - 2)


def test_boundaries():
    """При малом n не подменять бесконечные границы экстремумами выборки."""
    assert_equal(quantile_ci([1, 2, 3], 0.5), [-np.inf, np.inf])
    assert_equal(quantile_ci(range(1, 11), 0.1), [-np.inf, 4])
    assert_equal(quantile_ci(range(1, 11), 0.9), [7, np.inf])
    assert_equal(quantile_ci(range(1, 6), 0.5, confidence=0.9375), [1, 5])
    for q in (0, 1, np.nan):
        with assert_raises(ValueError):
            quantile_ci([1, 2], q)
    with assert_raises(ValueError):
        quantile_ci([1, 2], 0.5, "unknown")


def main():
    test_normal()
    test_exact_tails()
    test_boundaries()
    print("OK: normal ranks, beta quantiles, binomial tails, unbounded intervals")


if __name__ == "__main__":
    main()

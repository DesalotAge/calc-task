import numpy as np
from numpy.testing import assert_allclose, assert_equal, assert_raises

from variance_ci import variance_ci


def test_chi2():
    """Сумма квадратов отклонений равна 10, число степеней свободы — 4."""
    variance, std = variance_ci([1, 2, 3, 4, 5])
    assert_allclose(variance, [0.8974013, 20.64330496])
    assert_allclose(std ** 2, variance)


def test_bootstrap():
    """У выборки из 1 и 3 исправленная дисперсия в повторах равна 0 или 2."""
    variance, std = variance_ci([1, 3], "bootstrap", n_resamples=200, seed=42)
    assert_equal(variance, [0, 2])
    assert_allclose(std, [0, np.sqrt(2)])


def test_constant_and_invalid_samples():
    for method in ("chi2", "bootstrap"):
        intervals = variance_ci([7] * 4, method, n_resamples=20)
        assert_equal(intervals, (np.zeros(2), np.zeros(2)))
        with assert_raises(ValueError):
            variance_ci([7], method)
    with assert_raises(ValueError):
        variance_ci([1, 2], "unknown")


def test_large_offset():
    """Общий сдвиг не меняет ни один из двух интервалов."""
    sample = np.array([0, 2, 4, 6])
    for method in ("chi2", "bootstrap"):
        expected = variance_ci(sample, method, n_resamples=200, seed=42)
        shifted = variance_ci(sample + 1e16, method, n_resamples=200, seed=42)
        assert_allclose(shifted, expected)


def main():
    test_large_offset()
    test_chi2()
    test_bootstrap()
    test_constant_and_invalid_samples()
    print("OK: chi-square, bootstrap, standard deviation, constant and invalid samples")


if __name__ == "__main__":
    main()

import numpy as np
from numpy.testing import assert_allclose, assert_equal, assert_raises

from bootci import bootci


def test_percentiles():
    """Воспроизвести повторы независимым выбором индексов с возвращением."""
    sample = np.array([1, 2, 4, 8, 16])
    indices = np.random.default_rng(42).integers(0, 5, size=(500, 5))
    means = sample[indices].mean(axis=1)
    actual = bootci(np.mean, sample, confidence=0.8, n_resamples=500, seed=42)
    assert_allclose(actual, np.percentile(means, [10, 90]))


def test_custom_estimator():
    """Функция получает один вектор и возвращает число."""
    def spread(x):
        return max(x) - min(x)

    assert_equal(bootci(spread, [1, 4], n_resamples=200, seed=7), [0, 3])
    assert_equal(bootci(np.median, [5] * 4, n_resamples=20), [5, 5])


def test_invalid_input():
    for options in ({"confidence": 1}, {"n_resamples": 1}):
        with assert_raises(ValueError):
            bootci(np.mean, [1, 2], **options)
    with assert_raises(ValueError):
        bootci(lambda x: x, [1, 2], n_resamples=2)


def test_scalar_types():
    """При интерполяции процентилей разность 100 − (−100) не помещается в int8."""
    x = np.array([-100, 100], dtype=np.int8)
    interval = bootci(np.min, x, n_resamples=10, seed=2)
    assert_allclose(interval, [-100, 55])
    assert_equal(bootci(lambda y: y.mean() > 0, x, n_resamples=100, seed=2), [0, 1])


def main():
    test_scalar_types()
    test_percentiles()
    test_custom_estimator()
    test_invalid_input()
    print("OK: percentiles, custom estimator, constant sample, invalid input")


if __name__ == "__main__":
    main()

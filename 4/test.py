import numpy as np
from numpy.testing import assert_allclose, assert_raises

from estimates import estimates


def test_point_estimates():
    """Проверить делители n и n−1, поправку c4 и оба коэффициента."""
    result = estimates([1, 1, 1, 5])
    assert result["mean"] == 2
    assert result["median"] == 1
    assert result["variance"] == 3
    assert result["variance_unbiased"] == 4
    assert_allclose(result["std"], np.sqrt(3))
    assert result["std_corrected"] == 2
    assert_allclose(result["std_unbiased_normal"], np.sqrt(3 * np.pi / 2))
    assert_allclose(result["skewness"], 2)
    assert_allclose(result["excess"], 4)
    assert estimates([1, 2, 4, 9])["median"] == 3


def test_small_and_constant_samples():
    """Не выдавать смещённые коэффициенты, когда поправка не определена."""
    assert np.isnan(estimates([1, 2])["skewness"])
    assert np.isnan(estimates([1, 2, 3])["excess"])
    constant = estimates([3] * 5)
    assert constant["std_unbiased_normal"] == 0
    assert np.isnan(constant["skewness"]) and np.isnan(constant["excess"])
    with assert_raises(ValueError):
        estimates([1])


def test_large_offset():
    """Общий сдвиг меняет только среднее и медиану."""
    sample = np.array([0, 2, 4, 6])
    shifted = estimates(sample + 1e16)
    for name, value in estimates(sample).items():
        expected = value + 1e16 if name in ("mean", "median") else value
        assert_allclose(shifted[name], expected, rtol=0, atol=1e-12)


def main():
    test_large_offset()
    test_point_estimates()
    test_small_and_constant_samples()
    print("OK: point estimates, bias corrections, small and constant samples")


if __name__ == "__main__":
    main()

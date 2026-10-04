import matplotlib.pyplot as plt
from numpy.testing import assert_allclose, assert_equal
from scipy.stats import ecdf

from ecdf import ECDF


def test_distribution_values():
    """Проверить скачки ECDF, включая повторяющиеся наблюдения."""
    sample = [1, 2, 2, 4, 5]
    assert_allclose(
        ecdf(sample).cdf.evaluate([0, 1, 1.9, 2, 4, 5, 6]),
        [0, 0.2, 0.2, 0.6, 0.8, 1, 1],
    )


def test_quantiles_and_plot():
    """Проверить обратную ECDF и правосторонний ступенчатый график."""
    sample = [1, 2, 2, 4, 5]
    figure = plt.figure()
    try:
        assert_equal(
            ECDF(sample, [0, 0.2, 0.4, 0.5, 0.6, 0.8, 1]),
            [1, 1, 2, 2, 2, 4, 5],
        )
        assert plt.gca().lines[-1].get_drawstyle() == "steps-post"
        assert ECDF([1, 3], 0.5) == 1
        assert ECDF(sample, 0.6001) == 4
    finally:
        plt.close(figure)


def test_constant_samples():
    """Для постоянной выборки все квантили равны её значению."""
    figure = plt.figure()
    try:
        assert_equal(ECDF([7], [0, 0.5, 1]), [7, 7, 7])
        assert_equal(ECDF([3] * 4, [0, 0.5, 1]), [3, 3, 3])
    finally:
        plt.close(figure)


def main():
    plt.switch_backend("Agg")
    test_distribution_values()
    test_quantiles_and_plot()
    test_constant_samples()
    print("OK: ECDF, ties, jump boundaries, endpoint quantiles, singleton and constant samples")


if __name__ == "__main__":
    main()

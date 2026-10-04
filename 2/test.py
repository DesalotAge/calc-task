import matplotlib.pyplot as plt
import numpy as np

from kde import KDE


def test_density_and_normalization():
    """Сравнить KDE с суммой двух гауссиан и проверить её интеграл."""
    figure, axis = plt.subplots()
    try:
        # Для наблюдений -1 и 1 параметр bw_method=1 даёт дисперсию ядра 2.
        grid = np.linspace(-12, 12, 2001)
        assert KDE([-1, 1], bw_method=1, ind=grid, ax=axis) is axis
        grid, actual = axis.lines[0].get_data()
        expected = (
            np.exp(-(grid + 1) ** 2 / 4) + np.exp(-(grid - 1) ** 2 / 4)
        ) / (4 * np.sqrt(np.pi))
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)

        area = np.sum(np.diff(grid) * (actual[:-1] + actual[1:]) / 2)
        assert abs(area - 1) < 1e-6
    finally:
        plt.close(figure)


def test_degenerate_samples():
    """Проверить ошибки на постоянной выборке и единственном наблюдении."""
    cases = [([3, 3, 3], np.linalg.LinAlgError), ([3], ValueError)]
    for sample, expected_error in cases:
        figure, axis = plt.subplots()
        try:
            with np.testing.assert_raises(expected_error):
                KDE(sample, ax=axis)
        finally:
            plt.close(figure)


def main():
    plt.switch_backend("Agg")
    test_density_and_normalization()
    test_degenerate_samples()
    print("OK: analytic density, normalization, degenerate-sample behavior")


if __name__ == "__main__":
    main()

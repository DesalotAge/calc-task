import numpy as np
from numpy.testing import assert_allclose, assert_equal, assert_raises

from mean_ci import mean_ci


def test_normal_and_student():
    """Для 1,…,5 среднее равно 3, а его стандартная ошибка — √(1/2)."""
    sample = [1, 2, 3, 4, 5]
    for method, critical in [("normal", 1.959964), ("student", 2.776445)]:
        radius = critical / np.sqrt(2)
        assert_allclose(mean_ci(sample, method), [3 - radius, 3 + radius], atol=1e-6)
        assert_equal(mean_ci([2, 2], method), [2, 2])


def test_hora():
    """Для n=10 табличное критическое значение Колмогорова равно 0.409246."""
    sample = [4, 6] * 5
    assert_allclose(mean_ci(sample, "hora", bounds=(0, 10)), [0.907539, 9.092461], atol=1e-6)
    bounds = np.array([-100, 100], dtype=np.int8)
    actual = mean_ci([-10, 10] * 5, "hora", bounds=bounds)
    assert_allclose(actual, [-81.849217, 81.849217], atol=1e-6)
    assert_allclose(mean_ci([0] * 10, "hora", bounds=(0, 1)), [0, 0.409246], atol=1e-6)


def test_invalid_input():
    for bounds in (None, (2, 1), (0, 1), (0, np.inf)):
        with assert_raises(ValueError):
            mean_ci([1, 2], "hora", bounds=bounds)
    with assert_raises(ValueError):
        mean_ci([1, 2], "unknown")
    with assert_raises(ValueError):
        mean_ci([1, 2], confidence=0)


def test_large_offset():
    """Прибавляем сдвиг к готовым границам, чтобы избежать двойного округления."""
    sample = np.array([0, 2, 4, 6])
    for method in ("normal", "student"):
        assert_equal(mean_ci(sample + 1e16, method), mean_ci(sample, method) + 1e16)


def main():
    test_large_offset()
    test_normal_and_student()
    test_hora()
    test_invalid_input()
    print("OK: normal, Student, Hora-Hora, support limits, invalid input")


if __name__ == "__main__":
    main()

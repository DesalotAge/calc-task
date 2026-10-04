import numpy as np
from scipy.stats import norm

from mle import MLE


def normal_pdf(t, parameters):
    mean, log_standard_deviation = parameters
    return norm.pdf(t, loc=mean, scale=np.exp(log_standard_deviation))


def exponential_pdf(t, parameters):
    if t < 0:
        return 0
    rate = np.exp(parameters[0])
    return rate * np.exp(-rate * t)


def test_normal_parameters():
    """Проверить оценки среднего и дисперсии нормального распределения."""
    sample = np.array([-1, 0, 1, 2, 3])
    parameters = MLE(normal_pdf, sample, [0, 0])
    np.testing.assert_allclose(
        [parameters[0], np.exp(2 * parameters[1])],
        [sample.mean(), sample.var()],
        atol=1e-5, rtol=0,
    )


def test_exponential_rate():
    """Проверить оценку интенсивности экспоненциального распределения."""
    sample = np.array([0.5, 1, 1.5, 2, 3])
    parameters = MLE(exponential_pdf, sample, [0])
    np.testing.assert_allclose(
        np.exp(parameters[0]), 1 / sample.mean(),
        atol=1e-5, rtol=0,
    )


def test_optimization_failure():
    """Неудачная оптимизация должна завершаться явной ошибкой."""
    with np.testing.assert_raises(RuntimeError):
        MLE(lambda value, parameters: np.nan, [1], [0])


def main():
    test_normal_parameters()
    test_exponential_rate()
    test_optimization_failure()
    print("OK: normal mean/variance, exponential rate, optimization failure")


if __name__ == "__main__":
    main()

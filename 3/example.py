from pathlib import Path

import numpy as np
from scipy.stats import norm

from mle import MLE


def normal_pdf(t, parameters):
    mean, log_standard_deviation = parameters
    return norm.pdf(t, loc=mean, scale=np.exp(log_standard_deviation))


def main():
    """Оценить параметры нормальной модели дневных температур."""
    temperatures = np.loadtxt(Path(__file__).with_name("sample.txt"), ndmin=1)
    initial_parameters = [20, np.log(5)]
    parameters = MLE(normal_pdf, temperatures, initial_parameters)
    estimated_mean = parameters[0]
    estimated_standard_deviation = np.exp(parameters[1])

    print(
        f"n={temperatures.size}; normal MLE: mu={estimated_mean:.6f} C, "
        f"sigma={estimated_standard_deviation:.6f} C"
    )
    print(
        f"analytic MLE: mu={temperatures.mean():.6f} C, "
        f"sigma={temperatures.std():.6f} C"
    )
    np.testing.assert_allclose(
        [estimated_mean, estimated_standard_deviation],
        [temperatures.mean(), temperatures.std()],
        atol=1e-4, rtol=0,
    )

    densities = [normal_pdf(value, parameters) for value in temperatures]
    log_likelihood = np.log(densities).sum()
    print(f"Optimization converged; log_likelihood={log_likelihood:.6f}")


if __name__ == "__main__":
    main()

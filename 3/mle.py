import numpy as np
from scipy.optimize import minimize


def MLE(pdf, x, p0):
    """Оценить параметры плотности pdf(t, p), начиная поиск с вектора p0."""
    def negative_log_likelihood(parameters):
        densities = [pdf(value, parameters) for value in x]
        return -np.log(densities).sum()

    result = minimize(negative_log_likelihood, p0, method="BFGS")
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"MLE optimization failed: {result.message}")
    return result.x

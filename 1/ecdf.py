from numpy import quantile
from scipy.stats import ecdf


def ECDF(x, p):
    """Построить эмпирическую функцию распределения и вернуть квантили уровней p."""
    distribution = ecdf(x).cdf
    distribution.plot()
    return quantile(x, p, method="inverted_cdf")

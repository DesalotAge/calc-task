import numpy as np
from scipy.special import beta
from scipy.stats import kurtosis, skew


def estimates(x):
    """Вернуть точечные оценки по одномерной выборке."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if x.ndim != 1 or n < 2 or not np.isfinite(x).all():
        raise ValueError("Нужен вектор хотя бы из двух конечных чисел")

    # После сдвига малые различия между большими числами сохраняют точность.
    origin = x.mean()
    centered = x - origin
    variance = centered.var()
    corrected = variance * n / (n - 1)
    # Для нормальной выборки E[s] = c4 * sigma, где s² — исправленная дисперсия.
    c4 = np.sqrt(2 * np.pi / (n - 1)) / beta((n - 1) / 2, 0.5)
    return {
        "mean": origin + centered.mean(),
        "median": np.median(x),
        "variance": variance,
        "variance_unbiased": corrected,
        "std": np.sqrt(variance),
        "std_corrected": np.sqrt(corrected),
        "std_unbiased_normal": np.sqrt(corrected) / c4,
        "skewness": skew(centered, bias=False) if n >= 3 and variance > 0 else np.nan,
        "excess": kurtosis(centered, bias=False) if n >= 4 and variance > 0 else np.nan,
    }

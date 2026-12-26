import numpy as np
from scipy.stats import chi2

from task5.bootci import bootci


def variance_ci(x, method="chi2", confidence=0.95, n_resamples=10_000, seed=None):
    """Вернуть два интервала — для дисперсии и для СКО."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError("Нужен вектор хотя бы из двух конечных чисел")
    if not 0 < confidence < 1:
        raise ValueError("Уровень доверия должен лежать в (0, 1)")

    # Сдвиг сохраняет дисперсию и уменьшает потерю точности.
    x = x - x.mean()
    if method == "chi2":
        df = x.size - 1
        tail = (1 - confidence) / 2
        # Большему квантилю в знаменателе соответствует нижняя граница.
        quantiles = [chi2.isf(tail, df), chi2.ppf(tail, df)]
        interval = df * x.var(ddof=1) / quantiles
    elif method == "bootstrap":
        interval = bootci(lambda sample: sample.var(ddof=1), x, confidence, n_resamples, seed)
    else:
        raise ValueError("Выберите chi2 или bootstrap")
    return interval, np.sqrt(interval)

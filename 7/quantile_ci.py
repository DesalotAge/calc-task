from bisect import bisect_right

import numpy as np
from scipy.stats import beta, norm


def quantile_ci(x, q, method="exact", confidence=0.95):
    """Вернуть интервал для квантили уровня q по порядковым статистикам."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if x.ndim != 1 or not n or not np.isfinite(x).all():
        raise ValueError("Нужен непустой вектор конечных чисел")
    if not (0 < q < 1 and 0 < confidence < 1):
        raise ValueError("q и уровень доверия должны лежать в (0, 1)")

    tail = (1 - confidence) / 2
    if method == "normal":
        # Нормальная аппроксимация числа наблюдений ниже квантили.
        radius = norm.isf(tail) * np.sqrt(n * q * (1 - q))
        lower = max(0, int(np.ceil(n * q - radius)))
        upper = min(n + 1, int(np.ceil(n * q + radius)))
    elif method == "exact":
        # F(X_(k)) ~ Beta(k, n + 1 - k). В каждом хвосте оставляем не более tail.
        def critical_value(k):
            return beta.isf(tail, k, n + 1 - k)

        ranks = range(1, n + 1)
        lower = bisect_right(ranks, q, key=critical_value)
        upper = n + 1 - bisect_right(ranks, 1 - q, key=critical_value)
    else:
        raise ValueError("Выберите normal или exact")

    # При нехватке данных одна или обе границы могут быть бесконечными.
    ordered = np.r_[-np.inf, np.sort(x), np.inf]
    return ordered[[lower, upper]]

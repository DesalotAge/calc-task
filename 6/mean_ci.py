import numpy as np
from scipy.stats import kstwo, norm, t


def mean_ci(x, method="normal", confidence=0.95, bounds=None):
    """Построить интервал для среднего методом normal, student или hora."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if x.ndim != 1 or n < 2 or not np.isfinite(x).all():
        raise ValueError("Нужен вектор хотя бы из двух конечных чисел")
    if not 0 < confidence < 1:
        raise ValueError("Уровень доверия должен лежать в (0, 1)")

    origin = x.mean()
    centered = x - origin
    if method in ("normal", "student"):
        law = norm if method == "normal" else t(n - 1)
        radius = law.isf((1 - confidence) / 2) * centered.std(ddof=1) / np.sqrt(n)
    elif method == "hora":
        if np.shape(bounds) != (2,):
            raise ValueError("Укажите известные границы распределения")
        a, b = map(float, bounds)
        if not np.isfinite([a, b]).all() or a >= b or x.min() < a or x.max() > b:
            raise ValueError("Выборка должна лежать в конечном отрезке [a, b]")
        radius = (b - a) * kstwo.ppf(confidence, n)
    else:
        raise ValueError("Выберите normal, student или hora")

    # Возвращаем сдвиг после вычисления обеих границ.
    interval = origin + (centered.mean() + np.array([-radius, radius]))
    return np.clip(interval, a, b) if method == "hora" else interval

import numpy as np


def bootci(est, x, confidence=0.95, n_resamples=10_000, seed=None):
    """Процентильный бутстреп-интервал для скалярной оценки est(x)."""
    x = np.asarray(x)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Нужен непустой вектор конечных чисел")
    if not 0 < confidence < 1 or n_resamples < 2:
        raise ValueError("Нужны уровень доверия в (0, 1) и хотя бы два повтора")

    rng = np.random.default_rng(seed)
    # В каждом повторе выбираем n наблюдений с возвращением.
    values = np.array(
        [est(rng.choice(x, x.size)) for _ in range(n_resamples)], dtype=float,
    )
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Оценка должна возвращать одно конечное число")
    tail = (1 - confidence) / 2
    return np.quantile(values, [tail, 1 - tail])

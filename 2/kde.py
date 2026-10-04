from pandas import Series


def KDE(x, **plot_options):
    """Построить гауссовскую KDE и вернуть оси графика Matplotlib."""
    observations = Series(x)
    return observations.plot.kde(**plot_options)

from pathlib import Path

from numpy import loadtxt

from quantile_ci import quantile_ci


def main():
    """Сравнить интервалы для 10-го процентиля времени ожидания."""
    waiting = loadtxt(Path(__file__).with_name("sample.txt"), ndmin=1)
    q = 0.1
    for method in ("normal", "exact"):
        interval = quantile_ci(waiting, q, method)
        print(f"q={q}, {method} 95% CI: {interval} min")


if __name__ == "__main__":
    main()

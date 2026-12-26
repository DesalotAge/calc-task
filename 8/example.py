from pathlib import Path

from numpy import loadtxt

from variance_ci import variance_ci


def main():
    """Сравнить интервалы для дисперсии и СКО максимальной температуры."""
    temperatures = loadtxt(Path(__file__).with_name("sample.txt"), ndmin=1)
    for method in ("chi2", "bootstrap"):
        variance, std = variance_ci(temperatures, method, seed=42)
        print(f"{method} 95% CI: variance {variance} °C², std {std} °C")


if __name__ == "__main__":
    main()

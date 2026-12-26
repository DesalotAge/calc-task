from pathlib import Path

from numpy import loadtxt

from mean_ci import mean_ci


def main():
    """Сравнить интервалы для среднего процента занятых в сельском хозяйстве."""
    shares = loadtxt(Path(__file__).with_name("sample.txt"), ndmin=1)
    print(f"Mean: {shares.mean():.2f}%")
    for method in ("normal", "student", "hora"):
        low, high = mean_ci(shares, method, bounds=(0, 100))
        print(f"{method} 95% CI: [{low:.2f}%, {high:.2f}%]")


if __name__ == "__main__":
    main()

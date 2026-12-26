from pathlib import Path

from numpy import loadtxt

from estimates import estimates


def main():
    """Оценить характеристики времени ожидания извержения."""
    waiting = loadtxt(Path(__file__).with_name("sample.txt"), ndmin=1)
    print(f"Old Faithful: n={waiting.size}, waiting time (minutes)")
    for name, value in estimates(waiting).items():
        print(f"{name}: {value:.6f}")


if __name__ == "__main__":
    main()

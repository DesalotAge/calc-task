from pathlib import Path

import matplotlib.pyplot as plt
from numpy import loadtxt

from ecdf import ECDF


def main():
    """Показать квантили времени ожидания и сохранить график ECDF."""
    plt.switch_backend("Agg")
    task_directory = Path(__file__).resolve().parent
    waiting_times = loadtxt(task_directory / "sample.txt", ndmin=1)
    probabilities = [0.1, 0.5, 0.9]
    quantiles = ECDF(waiting_times, probabilities)
    print("Quantiles [0.1, 0.5, 0.9] (minutes):", quantiles)

    plt.scatter(
        quantiles, probabilities,
        color="tab:red", zorder=3, label="10%, 50%, 90% quantiles",
    )
    plt.xlabel("Waiting time to next eruption (minutes)")
    plt.ylabel("Empirical probability Fn(t)")
    plt.title(f"Old Faithful: ECDF ({waiting_times.size} measurements)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.savefig(task_directory / "ecdf.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()

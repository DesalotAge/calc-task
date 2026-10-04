from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from kde import KDE


def main():
    """Сравнить два варианта сглаживания длительности извержений."""
    plt.switch_backend("Agg")
    task_directory = Path(__file__).resolve().parent
    eruption_durations = np.loadtxt(task_directory / "sample.txt", ndmin=1)
    figure, axes = plt.subplots(
        1, 2, figsize=(10, 4), sharex=True, sharey=True, constrained_layout=True,
    )

    KDE(eruption_durations, ax=axes[0])
    KDE(eruption_durations, bw_method=0.15, ax=axes[1])
    axes[0].set_title("Scott's rule")
    axes[1].set_title("Bandwidth factor 0.15")
    for axis in axes:
        axis.set(xlabel="Eruption duration (min)", ylabel="Density")

    figure.suptitle(f"Old Faithful: {eruption_durations.size} observed eruptions")
    output_path = task_directory / "kde.png"
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()

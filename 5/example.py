from pathlib import Path

import numpy as np

from bootci import bootci


def main():
    """Оценить медиану длительности извержения и её доверительный интервал."""
    durations = np.loadtxt(Path(__file__).with_name("sample.txt"), ndmin=1)
    interval = bootci(np.median, durations, seed=42)
    print(f"Median: {np.median(durations):.3f} min, 95% bootstrap CI: {interval} min")


if __name__ == "__main__":
    main()

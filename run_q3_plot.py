"""Question 3: figure of the out-of-sample comparison (deterministic vs stochastic prices vs central dispatch).

Needs the outputs of run_q3_evaluation.py (results/q3_eval_<model>.csv) and run_q3_central_check.py.

    python run_q3_plot.py        # writes results/q3_oos_comparison.png and .pdf
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("results")
MODELS = [("N1", r"$\mathcal{DP}$ (deterministic)", "#7f7f7f", "--"),
          ("E_N5_noreq", r"$\mathcal{SDP}^{E}$, $N=5$", "#d62728", "-"),
          ("E_N10_noreq", r"$\mathcal{SDP}^{E}$, $N=10$", "#1f77b4", "-")]


def column(file: Path, name: str, row_filter=None) -> np.ndarray:
    with file.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if row_filter is None or row_filter(r)]
    return np.array([float(r[name]) for r in rows])


def main():
    central = column(RESULTS / "q3_central_check_N5.csv", "cost_C", lambda r: r["set"] == "out-of-sample")
    data = {key: (column(RESULTS / f"q3_eval_{key}.csv", "cost"),
                  column(RESULTS / f"q3_eval_{key}.csv", "penalty")) for key, *_ in MODELS}

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    p = np.arange(1, len(central) + 1) / len(central)
    for key, label, color, style in MODELS:
        ax[0].step(np.sort(data[key][0]), p, where="post", color=color, ls=style, label=label)
    ax[0].step(np.sort(central), p, where="post", color="black", lw=0.9, ls=":",
               label=r"$\mathcal{C}$ (perfect information)")
    ax[0].set_xlabel("community cost on the day [DKK]")
    ax[0].set_ylabel("share of the 100 days [-]")
    ax[0].set_title("Distribution of the out-of-sample cost")
    ax[0].legend(fontsize=8, loc="lower right")
    ax[0].grid(alpha=.3)

    gaps = [data[key][0] - central for key, *_ in MODELS]
    ax[1].boxplot(gaps, whis=(5, 95), showfliers=True, widths=0.5,
                  medianprops={"color": "black"}, flierprops={"markersize": 3})
    ax[1].set_xticks(range(1, len(MODELS) + 1))
    ax[1].set_xticklabels([f"{m[1]}\nmean penalty {data[m[0]][1].mean():.2f}" for m in MODELS], fontsize=8)
    ax[1].set_ylabel(r"cost above $\mathcal{C}$ on the same day [DKK]")
    ax[1].set_title("Loss against central dispatch (whiskers 5\u201395 %)")
    ax[1].grid(alpha=.3, axis="y")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RESULTS / f"q3_oos_comparison.{ext}", dpi=200)
    for key, label, *_ in MODELS:
        gap = data[key][0] - central
        print(f"{key:<12} mean loss vs C {gap.mean():6.2f} DKK, 95% quantile {np.percentile(gap, 95):6.2f}, "
              f"max {gap.max():6.2f}")
    print(f"written to {RESULTS / 'q3_oos_comparison.png'}")


if __name__ == "__main__":
    main()
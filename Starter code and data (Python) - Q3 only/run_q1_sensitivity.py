import csv
from dataclasses import replace
from functools import cache
from pathlib import Path

import gurobipy as gp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from run_q1 import Q1Model
from src.data_loader import CommunityData, load_community


def with_discount(base: CommunityData, discount: float) -> CommunityData:
    return replace(base, contract=replace(base.contract, tariff_discount_ratio=discount))


def with_feeder_cap(base: CommunityData, cap_kW: float) -> CommunityData:
    contract = base.contract
    scale = cap_kW / contract.capacity_limit_kW[0]
    return replace(
        base,
        contract=replace(
            contract,
            capacity_limit_kW=contract.capacity_limit_kW * scale,
            capacity_limit_daily_energy_kWh=contract.capacity_limit_daily_energy_kWh * scale,
            capacity_limit_daily_energy_factor=contract.capacity_limit_daily_energy_factor * scale,
            individual_capacity_limit_kW={
                member: cap * scale for member, cap in contract.individual_capacity_limit_kW.items()
            },
        ),
    )


def first_break_even(values, savings):
    """Refine the first crossing from a loss to a gain, if the sweep brackets one."""
    for low, high in zip(values[:-1], values[1:]):
        if savings(low) < 0 <= savings(high):
            # Bisect an interval with a loss at its lower end and a gain at its upper end.
            while high - low > 1e-5:
                midpoint = (low + high) / 2
                if savings(midpoint) >= 0:
                    high = midpoint
                else:
                    low = midpoint
            return (low + high) / 2
    return None


def plot_sweeps(sweeps, evaluate, thresholds, base, output):
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.6), sharex="col", layout="constrained")
    axes[1, 0].sharey(axes[1, 1])
    styles = {
        "R": (r"$\mathcal{R}$  No contract", "#505660", "--", 1.4),
        "I": (r"$\sum_i\mathcal{I}_i$  Individual contracts", "#a14503", "-.", 2.0),
        "C": (r"$\mathcal{C}$  Community contract","#1259a0", "-", 2.2),
    }
    for column, (sweep, values) in enumerate(sweeps.items()):
        for row, metric in enumerate(("savings_DKK", "feeder_exceedance_kWh")):
            ax = axes[row, column]
            ax.grid(axis="y", color="#e5e7eb", lw=0.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            for model, (label, color, line, width) in styles.items():
                y = [evaluate(sweep, x)[model][metric] for x in values]
                ax.plot(values, y, color=color, linestyle=line, lw=width, label=label)
            ax.axvline(base[sweep], color="#9aa2ae", lw=1.1, linestyle=":", label="Base case")
            ax.tick_params(labelsize=9)
        for model in ("I", "C"):
            crossing = thresholds[sweep, model]
            if crossing is not None:
                color = styles[model][1]
                label = f"{crossing:.1%}" if sweep == "discount" else f"{crossing:.2f} kW"
                axes[0, column].scatter(crossing, 0, s=24, color=color, zorder=5)
                axes[0, column].annotate(
                    label, (crossing, 0), xytext=(0, -15 if model == "C" else 9),
                    textcoords="offset points", ha="center", fontsize=9, color=color,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
                )
    axes[0, 0].set_title(f"Vary discount  |  cap {base['cap']:.2f} kW", loc="left")
    axes[0, 1].set_title(f"Vary feeder cap  |  discount {base['discount']:.0%}", loc="left")
    axes[0, 0].set_ylabel("Savings vs. reference [DKK/day]")
    axes[1, 0].set_ylabel("Feeder exceedance [kWh/day]")
    axes[1, 0].set_xlabel("Tariff discount")
    axes[1, 1].set_xlabel("Feeder cap [kW]")
    axes[1, 0].xaxis.set_major_formatter(PercentFormatter(xmax=1))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=4, frameon=False)
    fig.savefig(output, metadata={"Title": "Q1 contract sensitivity, base community d1"})
    plt.close(fig)


def run_sensitivity(env: gp.Env) -> None:
    base = load_community("base", day="d1")
    reference = Q1Model(base, mode="R").solve(env)
    reference_cost = reference.summary()["Total cost [DKK]"]
    base_values = {
        "discount": base.contract.tariff_discount_ratio,
        "cap": float(base.contract.capacity_limit_kW[0]),
    }
    variations = {"discount": with_discount, "cap": with_feeder_cap}
    sweeps = {
        "discount": sorted(set(np.linspace(0, 1, 21)) | {base_values["discount"]}),
        "cap": sorted(set(np.arange(6, 30.01, 0.5)) | {base_values["cap"]}),
    }

    @cache
    def evaluate(sweep, value):
        case = variations[sweep](base, value)
        # The reference dispatch stays fixed. Assess all three models at the same cap.
        cap = case.contract.capacity_limit_kW
        assessed_reference = replace(
            reference, feeder_exceedance_kW=np.maximum(reference.feeder_import_kW - cap, 0)
        )
        results = {"R": assessed_reference}
        results.update({mode: Q1Model(case, mode=mode).solve(env) for mode in ("I", "C")})
        comparisons = {}
        for model, result in results.items():
            summary = result.summary()
            cost = summary["Total cost [DKK]"]
            exceedance = summary["Feeder exceedance [kWh]"]
            comparisons[model] = {
                "sweep": sweep,
                "model": model,
                "tariff_discount": case.contract.tariff_discount_ratio,
                "feeder_cap_kW": cap[0],
                "total_cost_DKK": cost,
                "savings_DKK": reference_cost - cost,
                "feeder_exceedance_kWh": exceedance,
                "avoided_exceedance_kWh": assessed_reference.feeder_exceedance_kW.sum() - exceedance,
                "peak_import_kW": summary["Peak feeder import [kW]"],
                "penalties_DKK": summary["Total penalties [DKK]"],
            }
        return comparisons

    thresholds = {}
    rows = []
    for sweep, values in sweeps.items():
        for model in ("I", "C"):
            threshold = first_break_even(values, lambda x: evaluate(sweep, x)[model]["savings_DKK"])
            thresholds[sweep, model] = threshold
            if threshold is None:
                print(f"{sweep}, {model}: no break-even within the range")
            else:
                display = f"{threshold:.2%}" if sweep == "discount" else f"{threshold:.3f} kW"
                print(f"{sweep}, {model}: break-even at {display}")
        refined_values = [x for (name, _), x in thresholds.items() if name == sweep and x is not None]
        for value in sorted(set(values + refined_values)):
            rows.extend(evaluate(sweep, value).values())

    output = Path("results")
    output.mkdir(exist_ok=True)
    csv_path = output / "q1_sensitivity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure_path = output / "q1_sensitivity.png"
    plot_sweeps(sweeps, evaluate, thresholds, base_values, figure_path)
    print(f"Saved {csv_path} and {figure_path}")


def main():
    version = ".".join(map(str, gp.gurobi.version()))
    print(f"Q1 sensitivity (Gurobi {version})")
    with gp.Env(params={"OutputFlag": 0}) as env:
        run_sensitivity(env)


if __name__ == "__main__":
    main()

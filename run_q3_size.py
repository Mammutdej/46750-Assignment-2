"""Question 3, part D: size of the stochastic pricing models as a function of N and of the members.

Builds (does not solve) every model variant for several N, counts variables, binaries, linear
constraints and indicator constraints, and checks them against the closed-form expressions of the
report. Runs with the size-limited licence because nothing is optimised.

    python run_q3_size.py            # writes results/q3_model_size.csv and prints the formulas
"""

import csv
from pathlib import Path

import gurobipy as gp
import numpy as np

from run_q3 import Q3StochasticPricingModel, draw_scenarios
from src.data_loader import load_community

T = 24
VARIANTS = {
    "E": {},
    "CVaR": dict(risk_weight=0.5, alpha=0.8),
    "CC_cap_joint": dict(cc_families=("cap",), epsilon=0.2),
    "CC_cap_individual": dict(cc_families=("cap",), epsilon=0.2, cc_mode="individual"),
    "CC_budget": dict(cc_families=("budget",), epsilon=0.2),
}


def member_block(member) -> dict:
    """Closed-form size of one member's lower level in one scenario (primal + KKT + complementarity).

    x  primal variables          (load, deviation, PV, charge, discharge, SoC)
    m  linear rows (inequality m_in, equality m_eq)
    b  finite bounds on non-fixed variables; f fixed variables (PV at zero availability)
    duals = m + b + f; binaries = m_in + b (one per complementarity);
    indicator constraints = 2 x binaries; stationarity rows = x.
    """
    x, m_in, m_eq, b, f = 2 * T, 2 * T + 1, 0, 3 * T, 0      # load (lb, ub), deviation (lb); dev up/down, daily min
    if np.any(member.pv_available > 0):
        zero = int(np.sum(member.pv_available <= 0))
        x, b, f = x + T, b + 2 * (T - zero), f + zero
    if member.has_battery:
        x, m_eq, b = x + 3 * T, m_eq + T + 1, b + 6 * T        # SoC balance + terminal; 3 variables x (lb, ub)
    duals, binaries = m_in + m_eq + b + f, m_in + b
    return {"variables": x + duals + binaries, "binaries": binaries,
            "constraints": m_in + m_eq + x, "indicators": 2 * binaries}


def formula(community, n: int, variant: str) -> dict:
    """Closed-form size of SDP^variant with n scenarios."""
    blocks = [member_block(m) for m in community.members]
    per_scenario = {k: sum(b[k] for b in blocks) for k in blocks[0]}
    size = {"variables": T + n * (3 * T + per_scenario["variables"]),       # prices + meter (import, export, exceedance)
            "binaries": n * per_scenario["binaries"],
            "constraints": n * (2 * T + per_scenario["constraints"]),      # cap and balance rows per scenario
            "indicators": n * per_scenario["indicators"]}
    if variant == "CVaR":
        size["variables"] += 1 + n
        size["constraints"] += n
    if variant == "CC_cap_joint":
        size["variables"] += n; size["binaries"] += n; size["constraints"] += 1; size["indicators"] += n * T
    if variant == "CC_cap_individual":
        size["variables"] += n * T; size["binaries"] += n * T; size["constraints"] += T; size["indicators"] += n * T
    if variant == "CC_budget":
        size["variables"] += n; size["binaries"] += n; size["constraints"] += 1; size["indicators"] += n
    return size


def main():
    community = load_community("base", day="d1")
    rows = []
    with gp.Env(params={"OutputFlag": 0}) as env:
        for n in (1, 2, 5, 10):
            scenarios = draw_scenarios(n, seed=1)
            for variant, options in VARIANTS.items():
                with gp.Model(env=env) as model:
                    Q3StochasticPricingModel(community, scenarios, **options).build(model)
                    model.update()
                    counted = {"variables": model.NumVars, "binaries": model.NumBinVars,
                               "constraints": model.NumConstrs, "indicators": model.NumGenConstrs}
                expected = formula(community, n, variant)
                rows.append({"variant": variant, "N": n, **counted,
                             "formula_matches": counted == expected})
                print(f"N={n:<3} {variant:<18} " + " ".join(f"{k} {v:>7}" for k, v in counted.items())
                      + ("" if counted == expected else f"   formula {expected}"))

    print("\nPer member and per scenario (variables / binaries / constraints / indicators):")
    for archetype in sorted({m.archetype for m in community.members}, key=len):
        member = next(m for m in community.members if m.archetype == archetype)
        b = member_block(member)
        print(f"  {archetype:<10} {b['variables']:>5} / {b['binaries']:>4} / {b['constraints']:>4} / {b['indicators']:>4}")
    Path("results").mkdir(exist_ok=True)
    with open("results/q3_model_size.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

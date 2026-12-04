"""Question 3: central dispatch C per scenario (perfect information and direct control).

For every in-sample and out-of-sample scenario, solves the community model C of Question 1 on that
scenario's profiles. C is a lower bound on what any posted price can achieve in that scenario, so:
  - if C exceeds the cap in a scenario, no price vector can avoid exceedance there; a chance-constrained
    cap with epsilon below the share of such scenarios is infeasible;
  - the mean of C over the out-of-sample set is the wait-and-see benchmark for the stochastic prices.

    python run_q3_central_check.py --n 5        # writes results/q3_central_check_N5.csv
"""

import argparse
import csv
from pathlib import Path

import gurobipy as gp
import numpy as np

from run_q1 import Q1Model
from run_q3 import draw_scenarios, scenario_community
from src.data_loader import load_community


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--oos", type=int, default=100)
    args = parser.parse_args()
    base = load_community("base", day="d1")
    rows = []
    with gp.Env(params={"OutputFlag": 0}) as env:
        for label, seed, n in (("in-sample", 1, args.n), ("out-of-sample", 100, args.oos)):
            for k, scenario in enumerate(draw_scenarios(n, seed=seed)):
                result = Q1Model(scenario_community(base, scenario), "C").solve(env)
                exceed = float(np.sum(result.feeder_exceedance_kW))
                rows.append({"set": label, "scenario": k,
                             "cost_C": float(result.summary()["Total cost [DKK]"]),
                             "exceedance_C_kWh": exceed,
                             "hours_exceeded_C": int(np.sum(result.feeder_exceedance_kW > 1e-6))})
    for label in ("in-sample", "out-of-sample"):
        sub = [r for r in rows if r["set"] == label]
        cost = np.array([r["cost_C"] for r in sub])
        exc = np.array([r["exceedance_C_kWh"] for r in sub])
        print(f"{label:<14} C cost mean {cost.mean():8.2f}  p95 {np.percentile(cost, 95):8.2f}  "
              f"max {cost.max():8.2f} | scenarios where even C exceeds the cap: {np.mean(exc > 1e-6):.2f} "
              f"(mean {exc.mean():.3f} kWh)")
    if args.n <= 10:
        for r in rows[:args.n]:
            print(f"  in-sample scenario {r['scenario']}: C cost {r['cost_C']:.2f}, "
                  f"C exceedance {r['exceedance_C_kWh']:.3f} kWh in {r['hours_exceeded_C']} h")
    Path("results").mkdir(exist_ok=True)
    file = Path("results") / f"q3_central_check_N{args.n}.csv"
    with file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"written to {file}")


if __name__ == "__main__":
    main()
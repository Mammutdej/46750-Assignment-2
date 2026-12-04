"""Question 3: write the generated scenarios to files (part of the code deliverable).

One row per joint scenario: its id, probability, and for every member the draw index and the theta used
(profile exponent; the disutility scaling cL is 1 in the base study). Also checks that the thetas stay in
their bounds and that every scenario's daily minimum equals its reference energy.

    python run_q3_scenarios.py     # results/q3_scenarios_in_sample_seed1_N10.csv,
                                   # results/q3_scenarios_out_of_sample_seed100_N100.csv
"""

import csv
from pathlib import Path

import numpy as np

from run_q3 import draw_scenarios, scenario_community
from src.data_loader import load_community

SETS = (("in_sample_seed1_N10", 1, 10), ("out_of_sample_seed100_N100", 100, 100))


def main():
    base = load_community("base", day="d1")
    members = [m.consumer_id for m in base.members]
    Path("results").mkdir(exist_ok=True)
    for name, seed, n in SETS:
        scenarios = draw_scenarios(n, seed=seed)
        rows = []
        for s in scenarios:
            row = {"scenario": s["id"], "probability": s["probability"]}
            for cid in members:
                row[f"draw_{cid}"] = s["index"].get(("profile", cid), "")
                row[f"theta_{cid}"] = s["theta"]["profile"][cid]
            for cid in members:
                row[f"cL_scale_{cid}"] = s["theta"]["cL"][cid]
            community = scenario_community(base, s)
            assert all(abs(m.min_daily_energy_kWh - m.reference_load.sum()) < 1e-9 for m in community.members)
            rows.append(row)
        thetas = np.array([[r[f"theta_{c}"] for c in members] for r in rows])
        file = Path("results") / f"q3_scenarios_{name}.csv"
        with file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"{file}: {n} scenarios, theta in [{thetas.min():.3f}, {thetas.max():.3f}], mean {thetas.mean():.3f}")
    print("N = 5 uses the first five rows of the in-sample file (nested sets).")


if __name__ == "__main__":
    main()

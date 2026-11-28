"""Assignment 2, Q1 step 1. Put this file next to the starter package's main.py.

Keep run_q1.py in the same folder and use the starter environment with gurobipy.
Run: python run_q1_reference.py
"""

import numpy as np

from run_q1 import Q1Model
from src.data_loader import load_community


def main():
    community = load_community("base", day="d1")
    reference = Q1Model(community, mode="R").solve()
    feeder_import = reference.feeder_import_kW
    total_cost = reference.summary()["Total cost [DKK]"]
    feeder_cap = community.contract.capacity_limit_kW
    exceedance = reference.feeder_exceedance_kW

    print(f"Reference case R ({community.day}, {len(reference.members)} consumers, Gurobi)")
    print("Hour starting   Import [kW]   Cap [kW]   Above cap [kW]")
    for hour, (imports, cap, excess) in enumerate(
        zip(feeder_import, feeder_cap, exceedance)
    ):
        print(f"{hour:02d}:00           {imports:9.2f}   {cap:8.2f}   {excess:14.2f}")

    peak_hour = int(np.argmax(feeder_import))
    print(f"Daily import: {feeder_import.sum():.2f} kWh")
    print(f"Daily cost: {total_cost:.2f} DKK")
    print(f"Peak import: {feeder_import[peak_hour]:.2f} kW at {peak_hour:02d}:00")
    print(f"Hours above the cap: {np.count_nonzero(exceedance > 1e-7)}")
    print(f"Energy above the cap: {exceedance.sum():.2f} kWh")


if __name__ == "__main__":
    main()

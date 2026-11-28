import csv
from pathlib import Path

import gurobipy as gp
from gurobipy import GRB

from run_q1 import Q1Model, _optimize, load_community


def main():
    community = load_community("base", day="d1")
    model = Q1Model(community, mode="C")
    hours = range(len(community.energy_price))
    tolerance = 1e-6
    rows = []
    with gp.Env(params={"OutputFlag": 0, "FeasibilityTol": 1e-9, "OptimalityTol": 1e-9}) as env:
        central = model.solve(env)
        prices = central.balance_price_DKK_per_kWh

        for member in community.members:
            name = member.consumer_id
            schedule = central.members[name]
            with gp.Model(f"indifference_{name}", env=env) as follower:
                variables = model._add_member(follower, member)
                follower.update()
                net = [variables.net_demand(t) for t in hours]
                # Each period lasts one hour, so kW times price gives the hourly payment.
                daily_cost = follower.getObjective() + gp.quicksum(
                    float(prices[t]) * net[t] for t in hours
                )
                follower.setObjective(daily_cost, GRB.MINIMIZE)
                _optimize(follower)
                minimum_cost = follower.ObjVal
                central_cost = schedule.cost_DKK + float(prices @ schedule.net_import_kW)
                if abs(central_cost - minimum_cost) > tolerance:
                    raise RuntimeError(f"The centralized schedule is not optimal for {name}.")

                # Compare only schedules that achieve the same minimum daily cost.
                follower.addConstr(daily_cost == minimum_cost, name="optimal_daily_cost")
                for t in hours:
                    follower.setObjective(net[t], GRB.MINIMIZE)
                    _optimize(follower)
                    lower = follower.ObjVal

                    follower.setObjective(net[t], GRB.MAXIMIZE)
                    _optimize(follower)
                    upper = follower.ObjVal
                    if not lower - tolerance <= schedule.net_import_kW[t] <= upper + tolerance:
                        raise RuntimeError(f"The centralized schedule falls outside the range for {name}.")

                    rows.append({
                        "member": name,
                        "hour": f"{t:02d}:00",
                        "q1_balance_price_DKK_per_kWh": prices[t],
                        "minimum_daily_cost_DKK": minimum_cost,
                        "min_net_demand_kW": lower,
                        "max_net_demand_kW": upper,
                        "central_net_demand_kW": schedule.net_import_kW[t],
                        "indifferent": upper - lower > tolerance,
                    })

    print(f"Day {community.day} at the Q1 balance dual prices")
    print(f"Indifferent member-hours: {sum(row['indifferent'] for row in rows)}/{len(rows)}")
    print("\nHour   Indifferent members   Min import   Q1 import   Max import [kW]")
    for t in hours:
        hour = f"{t:02d}:00"
        hourly = [row for row in rows if row["hour"] == hour]
        count = sum(row["indifferent"] for row in hourly)
        min_import = max(0.0, sum(row["min_net_demand_kW"] for row in hourly))
        max_import = max(0.0, sum(row["max_net_demand_kW"] for row in hourly))
        print(f"{hour} {count:>21} {min_import:>12.2f} "
              f"{central.feeder_import_kW[t]:>11.2f} {max_import:>12.2f}")

    output = Path("results/q2_indifference.csv")
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()

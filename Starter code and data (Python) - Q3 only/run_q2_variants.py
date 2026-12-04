"""Question 2, variants DP^x: budget balance (BB), individual rationality (IR),
soft IR to find the blocking members, three-step decomposition and contract sweeps.

Builds on A's Q2PricingModel (run_q2.py) without modifying it.

    python run_q2_variants.py steps        # base case: DP^cap -> DP^BB -> DP^BB+IR (+ soft)
    python run_q2_variants.py sweep-beta   # discount beta^DSO
    python run_q2_variants.py sweep-cap    # cap factor f (base 1.3)
    python run_q2_variants.py plots        # figures from the sweep CSVs
    python run_q2_variants.py all          # everything above, in order

Outputs go to results/q2_*.csv.
"""
import copy
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from run_q1 import Q1Model, _add_meter
from run_q2 import Q2PricingModel
from src.data_loader import load_community

RESULTS = Path("results")
TOL = 1e-4                      # DKK, threshold for "worse off" / "blocking"
BASE_CAP_FACTOR = 1.3
NO_CAP_KW = 1e6                 # stands in for "no cap" in the reference case R
TIME_LIMIT_S = 300
SOFT_TIME_LIMIT_S = 900        # steps run; sweeps use TIME_LIMIT_S


# --------------------------------------------------------------------------- variants
@dataclass(frozen=True)
class Variant:
    name: str
    budget_balance: bool = False
    ir: str | None = None       # None, "R", "I" or "both" (= best outside option)
    soft_ir: bool = False       # slack on IR, minimized lexicographically before welfare


VARIANTS = {
    "cap":        Variant("DP^cap"),
    "bb":         Variant("DP^BB", budget_balance=True),
    "bb_ir":      Variant("DP^BB+IR", budget_balance=True, ir="both"),
    "bb_ir_soft": Variant("DP^BB+IR,soft", budget_balance=True, ir="both", soft_ir=True),
}


# --------------------------------------------------------------------------- benchmarks
def _hours(community):
    return range(len(community.energy_price))


def _solve_alone(community, member, env, discount, cap, penalty, export_limit=None):
    """One member behind its own meter. Returns (total daily cost, net demand profile)."""
    hours = _hours(community)
    cap = np.broadcast_to(np.asarray(cap, dtype=float), (len(hours),))  # A's meter wants a profile
    central = Q1Model(community, mode="C")
    with gp.Model(f"alone_{member.consumer_id}", env=env) as model:
        imports, exports = _add_meter(
            model,
            community.energy_price,
            community.import_tariff,
            community.export_tariff,
            discount,
            export_limit=export_limit,
            cap=cap,
            penalty_rate=penalty,
        )
        decisions = central._add_member(model, member)
        model.addConstrs(
            (imports[t] - exports[t] == decisions.net_demand(t) for t in hours),
            name="own_meter",
        )
        model.optimize()
        if model.Status != GRB.OPTIMAL:
            raise RuntimeError(f"Stand-alone problem of {member.consumer_id} not optimal")
        net = np.array([decisions.net_demand(t).getValue() for t in hours])
        return model.ObjVal, net


def benchmarks(community, env):
    """Member costs under R (no contract) and I (own contract, cap kappa_i * cap).
    kappa_i is proportional to the net daily import under R, as in the contract file."""
    contract = community.contract
    cost_R, net_R = {}, {}
    for member in community.members:
        cost_R[member.consumer_id], q = _solve_alone(
            community, member, env, discount=0.0, cap=NO_CAP_KW, penalty=0.0)
        net_R[member.consumer_id] = max(q.sum(), 0.0)

    total = sum(net_R.values())
    kappa = {i: net_R[i] / total for i in net_R}

    cost_I = {}
    for member in community.members:
        i = member.consumer_id
        cost_I[i], _ = _solve_alone(
            community, member, env,
            discount=contract.tariff_discount_ratio,
            cap=kappa[i] * np.asarray(contract.capacity_limit_kW, dtype=float),
            penalty=contract.penalty_DKK_per_kWh,
            export_limit=contract.export_capacity_limit_kW,
        )
    return {"R": cost_R, "I": cost_I, "kappa": kappa}


def _ir_benchmark(bench, which):
    if which == "R":
        return bench["R"]
    if which == "I":
        return bench["I"]
    return {i: min(bench["R"][i], bench["I"][i]) for i in bench["R"]}


# --------------------------------------------------------------------------- DP^x
def solve_variant(community, variant, bench, env, start=None, time_limit=TIME_LIMIT_S):
    pricing = Q2PricingModel(community)
    hours = pricing.hours

    # Record each member's local cost (disutility + PV) as A's build adds it.
    local = {}
    original_add_member = pricing.central._add_member

    def recording_add_member(model, member):
        model.update()
        first = model.NumVars
        decisions = original_add_member(model, member)
        model.update()
        new_vars = model.getVars()[first:]
        local[member.consumer_id] = gp.LinExpr([v.Obj for v in new_vars], new_vars)
        return decisions

    pricing.central._add_member = recording_add_member

    row = {"variant": variant.name}
    with gp.Model(variant.name, env=env) as model:
        v = pricing.build(model)
        names = list(v.member_payments)
        welfare = v.external_cost + gp.quicksum(local.values())
        member_cost = {i: v.member_payments[i] + local[i] for i in names}
        budget = gp.quicksum(v.member_payments.values()) - v.external_cost

        if variant.budget_balance:
            model.addConstr(budget == 0, name="budget_balance")

        slack = {}
        if variant.ir:
            target = _ir_benchmark(bench, variant.ir)
            for i in names:
                slack[i] = model.addVar(lb=0, ub=GRB.INFINITY if variant.soft_ir else 0,
                                        name=f"ir_slack_{i}")
                model.addConstr(member_cost[i] <= target[i] + slack[i], name=f"ir_{i}")

        if start:
            # Warm start from the DP^BB solution: same build, so variable names match.
            model.update()
            for var in model.getVars():
                if var.VarName in start["values"]:
                    var.Start = start["values"][var.VarName]
            if variant.ir:
                for i in names:
                    slack[i].Start = max(0.0, start["member_cost"][i] - target[i])
            model.Params.MIPFocus = 1          # prioritize finding feasible solutions

        if variant.soft_ir:
            # Least total compensation. A single objective gives a proven lower bound
            # (ObjBound): bound > 0 proves DP^BB+IR infeasible. Welfare is reported, not optimized.
            model.setObjective(gp.quicksum(slack.values()), GRB.MINIMIZE)

        model.Params.MIPGap = 1e-6
        model.Params.TimeLimit = time_limit
        model.optimize()

        row["runtime_s"] = model.Runtime
        if model.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD) or model.SolCount == 0:
            row["status"] = "infeasible" if model.Status != GRB.TIME_LIMIT else "no solution"
            return row, None, None
        row["status"] = "optimal" if model.Status == GRB.OPTIMAL else "time limit"

        imports = np.array([v.imports[t].X for t in hours])
        cap = np.asarray(community.contract.capacity_limit_kW, dtype=float)
        row.update({
            "welfare_cost_DKK": welfare.getValue(),
            "external_cost_DKK": v.external_cost.getValue(),
            "manager_budget_DKK": budget.getValue(),
            "peak_import_kW": imports.max(),
            "exceedance_kWh": np.maximum(imports - cap, 0).sum(),
            "hours_above_cap": int((imports > cap + 1e-6).sum()),
        })
        members = []
        for i in names:
            cost = member_cost[i].getValue()
            members.append({
                "variant": variant.name,
                "member": i,
                "cost_DKK": cost,
                "gain_vs_R_DKK": bench["R"][i] - cost,
                "gain_vs_I_DKK": bench["I"][i] - cost,
                "ir_slack_DKK": slack[i].X if i in slack else 0.0,
            })
        row["worse_than_R"] = sum(m["gain_vs_R_DKK"] < -TOL for m in members)
        row["worse_than_I"] = sum(m["gain_vs_I_DKK"] < -TOL for m in members)
        row["blocking_members"] = " ".join(m["member"] for m in members
                                           if m["ir_slack_DKK"] > TOL)
        row["compensation_DKK"] = sum(m["ir_slack_DKK"] for m in members)
        row["prices"] = [v.prices[t].X for t in hours]
        if variant.soft_ir:
            row["compensation_lower_bound_DKK"] = max(model.ObjBound, 0.0)
            row["mip_gap"] = model.MIPGap
        solution = {"values": {var.VarName: var.X for var in model.getVars()},
                    "member_cost": {m["member"]: m["cost_DKK"] for m in members}}
        return row, members, solution


def run_all_variants(community, env, keys=("cap", "bb", "bb_ir_soft"), soft_limit=SOFT_TIME_LIMIT_S):
    """Hard IR is not solved separately: the soft run minimizes total compensation first,
    so compensation 0 means DP^BB+IR is feasible and the soft solution is its optimum;
    compensation > 0 means DP^BB+IR is infeasible and names the blocking members."""
    print("Solving benchmarks R and I for each member...", flush=True)
    bench = benchmarks(community, env)
    c_cost = Q1Model(community, mode="C").solve(env).summary()["Total cost [DKK]"]
    print(f"  done. C cost = {c_cost:.2f} DKK", flush=True)
    rows, members, bb_solution = [], [], None
    for key in keys:
        limit = soft_limit if VARIANTS[key].soft_ir else TIME_LIMIT_S
        print(f"Solving {VARIANTS[key].name} (limit {limit} s)...", flush=True)
        start = bb_solution if VARIANTS[key].ir else None
        row, mem, solution = solve_variant(community, VARIANTS[key], bench, env, start, limit)
        print(f"  {row['status']} in {row['runtime_s']:.1f} s", flush=True)
        if key == "bb":
            bb_solution = solution
        if "welfare_cost_DKK" in row:
            row["welfare_loss_vs_C_DKK"] = row["welfare_cost_DKK"] - c_cost
        if key == "bb_ir_soft" and "compensation_DKK" in row:
            if row["compensation_DKK"] <= TOL:
                row["hard_IR_feasible"] = "yes"
            elif row["compensation_lower_bound_DKK"] > TOL:
                row["hard_IR_feasible"] = "no (proven)"
            else:
                row["hard_IR_feasible"] = "unknown"
            print(f"  compensation {row['compensation_DKK']:.2f} DKK, proven lower bound "
                  f"{row['compensation_lower_bound_DKK']:.2f} DKK -> IR feasible: "
                  f"{row['hard_IR_feasible']}", flush=True)
        rows.append(row)
        members += mem or []
    return rows, members, bench, c_cost


# --------------------------------------------------------------------------- output
def _write(path, rows):
    if not rows:
        return
    RESULTS.mkdir(exist_ok=True)
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with (RESULTS / path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {RESULTS / path}")


def _print_summary(rows):
    print(f"{'variant':<16}{'status':<12}{'loss vs C':>10}{'budget':>9}"
          f"{'exceed':>8}{'<R':>4}{'<I':>4}{'comp.':>8}  blocking")
    for r in rows:
        if "welfare_cost_DKK" not in r:
            print(f"{r['variant']:<16}{r['status']:<12}")
            continue
        print(f"{r['variant']:<16}{r['status']:<12}{r['welfare_loss_vs_C_DKK']:>10.2f}"
              f"{r['manager_budget_DKK']:>9.2f}{r['exceedance_kWh']:>8.2f}"
              f"{r['worse_than_R']:>4}{r['worse_than_I']:>4}{r['compensation_DKK']:>8.2f}"
              f"  {r['blocking_members']}")


# --------------------------------------------------------------------------- experiments
def steps(soft_limit=SOFT_TIME_LIMIT_S):
    community = load_community("base", day="d1")
    with gp.Env(params={"OutputFlag": 0}) as env:
        rows, members, bench, c_cost = run_all_variants(community, env, soft_limit=soft_limit)

        # Validation against Q1: benchmarks must match Martin's R and I totals.
        for mode in ("R", "I"):
            try:
                q1 = Q1Model(community, mode=mode).solve(env).summary()["Total cost [DKK]"]
                print(f"Check {mode}: sum of benchmarks {sum(bench[mode].values()):.2f} "
                      f"vs Q1 {q1:.2f} DKK")
            except Exception as err:          # noqa: BLE001
                print(f"Could not run Q1 mode {mode} for the check: {err}")
    print(f"C (central dispatch) cost: {c_cost:.2f} DKK\n")
    _print_summary(rows)
    _write("q2_steps_summary.csv", rows)
    _write("q2_steps_members.csv", members)
    _write("q2_benchmarks.csv", [{"member": i, "cost_R_DKK": bench["R"][i],
                                  "cost_I_DKK": bench["I"][i], "kappa": bench["kappa"][i]}
                                 for i in bench["R"]])


def sweep(parameter, values, soft_limit=TIME_LIMIT_S):
    base = load_community("base", day="d1")
    rows, members = [], []
    with gp.Env(params={"OutputFlag": 0}) as env:
        for value in values:
            community = copy.deepcopy(base)
            if parameter == "beta":
                community.contract.tariff_discount_ratio = value
            else:
                community.contract.capacity_limit_kW = (
                    np.asarray(community.contract.capacity_limit_kW, dtype=float)
                    * value / BASE_CAP_FACTOR)
            print(f"\n{parameter} = {value}")
            r, m, _, _ = run_all_variants(community, env, soft_limit=soft_limit)
            for x in r + m:
                x[parameter] = value
            _print_summary(r)
            rows += r
            members += m
    _write(f"q2_sweep_{parameter}_summary.csv", rows)
    _write(f"q2_sweep_{parameter}_members.csv", members)


def plots():
    """Figures for the report. Left: members worse off than R under DP^cap and DP^BB.
    Right: IR compensation found, proven lower bound, and the aggregate bound
    max(0, J^C - J^R) that no internal settlement can beat."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base_cap_kw = 9.39
    bench_path = RESULTS / "q2_benchmarks.csv"
    with bench_path.open(encoding="utf-8") as f:
        j_r = sum(float(r["cost_R_DKK"]) for r in csv.DictReader(f))

    labels = {"DP^cap": r"$\mathcal{DP}^{cap}$", "DP^BB": r"$\mathcal{DP}^{BB}$"}
    for parameter, xlabel, to_x in (
            ("beta", r"tariff discount $\beta^{DSO}$", lambda v: v),
            ("cap_factor", "feeder cap [kW]", lambda v: v * base_cap_kw / BASE_CAP_FACTOR)):
        path = RESULTS / f"q2_sweep_{parameter}_summary.csv"
        if not path.exists():
            print(f"Skipping {path}: run the sweep first")
            continue
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        def sel(name):
            return [r for r in rows if r["variant"] == name and r.get("welfare_cost_DKK")]

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for name, marker in (("DP^cap", "o-"), ("DP^BB", "s-")):
            pts = sel(name)
            axes[0].plot([to_x(float(r[parameter])) for r in pts],
                         [int(r["worse_than_R"]) for r in pts], marker, label=labels[name])
        axes[0].set(xlabel=xlabel, ylabel=r"members worse off than $\mathcal{R}$")

        soft = sel("DP^BB+IR,soft")
        cap_rows = {r[parameter]: r for r in sel("DP^cap")}
        x = [to_x(float(r[parameter])) for r in soft]
        axes[1].plot(x, [float(r["compensation_DKK"]) for r in soft], "o-",
                     label="compensation found")
        axes[1].plot(x, [float(r.get("compensation_lower_bound_DKK") or 0) for r in soft], "s--",
                     label="proven lower bound")
        agg = []
        for r in soft:
            c = cap_rows[r[parameter]]
            j_c = float(c["welfare_cost_DKK"]) - float(c["welfare_loss_vs_C_DKK"])
            agg.append(max(0.0, j_c - j_r))
        axes[1].plot(x, agg, "k:", label=r"$\max(0,\ J^{\mathcal{C}} - J^{\mathcal{R}})$")
        axes[1].set(xlabel=xlabel, ylabel=r"IR compensation $\sum_i \sigma_i$ [DKK/day]")
        for ax in axes:
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        out = RESULTS / f"q2_sweep_{parameter}.png"
        fig.savefig(out, dpi=200)
        print(f"Saved {out}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "steps"
    if command == "steps":
        steps()
    elif command == "sweep-beta":
        sweep("beta", [0.0, 0.25, 0.5, 0.75, 0.9])
    elif command == "sweep-cap":
        sweep("cap_factor", [1.0, 1.1, 1.2, 1.3, 1.5, 1.8])
    elif command == "plots":
        plots()
    elif command == "fast":
        # About 30 minutes: shorter soft-IR limits and three points per sweep.
        steps(soft_limit=600)
        sweep("beta", [0.25, 0.5, 0.9], soft_limit=120)
        sweep("cap_factor", [1.1, 1.3, 1.5], soft_limit=120)
        plots()
    elif command == "all":
        steps()
        sweep("beta", [0.0, 0.25, 0.5, 0.75, 0.9])
        sweep("cap_factor", [1.0, 1.1, 1.2, 1.3, 1.5, 1.8])
        plots()
    else:
        sys.exit(__doc__)
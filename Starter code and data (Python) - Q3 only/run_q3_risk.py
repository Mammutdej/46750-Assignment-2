"""Question 3, part D: risk-averse (SDP^CVaR) and chance-constrained (SDP^CC) pricing models.

Solves a family of stochastic pricing models on the same in-sample scenarios, saves their price
vectors as results/q3_prices_<model>.csv (the format read by run_q3_evaluation.py), evaluates every
price vector on the same out-of-sample set, and writes one table and the figures of the study.

Agreed settings (shared with the rest of Q3, so all results are comparable):
    in-sample seed 1, out-of-sample seed 100 with 100 scenarios, TimeLimit 1800 s, MIPGap 1 %.

Examples (one command per experiment of the report):
    python run_q3_risk.py --study cvar --n 5      # beta sweep of SDP^CVaR at alpha = 0.8
    python run_q3_risk.py --study cc   --n 5      # epsilon sweep of SDP^CC (cap, joint)
    python run_q3_risk.py --study cc   --n 10
    python run_q3_risk.py --study ccbudget --n 5  # epsilon sweep of the budget chance constraint
    python run_q3_risk.py --study all  --n 5      # everything above for one N
    python run_q3_risk.py --study validate        # N = 1 at theta = 1: every variant = deterministic DP
    python run_q3_risk.py --study all --n 2 --community small --oos 20   # quick check (restricted licence)
"""

import argparse
import csv
import time
from dataclasses import replace
from pathlib import Path

import gurobipy as gp
import matplotlib
from gurobipy import GRB
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_q1 import Q1Model, _optimize, _values
from run_q3 import Q3StochasticPricingModel, draw_scenarios, outside_options, scenario_community
from run_q3_evaluation import Q3PriceEvaluation
from src.data_loader import CommunityData, load_community

IN_SAMPLE_SEED = 1
OUT_OF_SAMPLE_SEED = 100
RESULTS = Path("results")
SMALL_MEMBERS = ("C1", "C4_PV")    # reduced community used only to test the code paths


def small_community(base: CommunityData, ids=SMALL_MEMBERS, factor: float = 2.0) -> CommunityData:
    """Member-mix variation (Table 11 a) used only for testing the code paths: the listed members,
    the cap recomputed as factor x E^R / 24 from this mix's own reference model R, shares renormalised.
    factor = 2.0 because two members cannot meet the base factor 1.3 (C exceeds it); at 2.0 the cap
    binds C in 7 hours with zero exceedance at theta = 1."""
    community = replace(base, members=[m for m in base.members if m.consumer_id in ids])
    reference = Q1Model(community, "R").solve()
    energy = float(reference.feeder_import_kW.sum())
    cap = np.full(24, factor * energy / 24)
    net = {n: max(float(s.net_import_kW.sum()), 0.0) for n, s in reference.members.items()}
    share = {n: v / sum(net.values()) for n, v in net.items()}
    contract = replace(base.contract, capacity_limit_kW=cap, capacity_limit_daily_energy_kWh=factor * energy,
                       capacity_limit_daily_energy_factor=factor,
                       share=share, individual_capacity_limit_kW={n: k * cap for n, k in share.items()})
    return replace(community, community="small", contract=contract)


def model_grid(study: str, n: int) -> list[tuple[str, dict]]:
    """Named configurations (superscripts of the report) of one study at N in-sample scenarios.
    epsilon is put on the grid k / N: with N equiprobable scenarios only these levels differ."""
    eps_grid = [k / n for k in range(0, min(n, 4))]
    alpha = 0.8 if n <= 5 else 0.9       # keeps (1 - alpha) N >= 1 scenario in the tail
    grid = [("E", {})]
    if study in ("cvar", "all"):
        grid += [(f"CVaR_a{alpha:g}_b{b:g}", dict(risk_weight=b, alpha=alpha)) for b in (0.25, 0.5, 0.75, 0.95)]
    if study in ("cc", "all"):
        grid += [(f"CC_cap_eps{e:.2f}", dict(cc_families=("cap",), epsilon=e)) for e in eps_grid]
        grid += [(f"CCi_cap_eps{e:.2f}", dict(cc_families=("cap",), epsilon=e, cc_mode="individual"))
                 for e in eps_grid[1:2]]
    if study in ("ccbudget", "all"):
        grid += [(f"CC_budget_eps{e:.2f}", dict(cc_families=("budget",), epsilon=e)) for e in eps_grid]
    return grid


def solve_variant(community, scenarios, outside, options, env, time_limit, gap, requirements, starts=()):
    """Build and solve one SDP^x; return prices [DKK/kWh] and in-sample metrics.

    Warm start: for each candidate price vector in `starts`, the model is first solved with the
    prices fixed (only the anticipated responses are free, which is fast). The best feasible
    candidate becomes a complete MIP start for the free model. Candidates that are infeasible for
    the variant (e.g. a chance constraint the prices cannot meet) are skipped. time_limit [s] is
    the total for both phases; at most 40 % of it goes to the warm starts.
    """
    kwargs = dict(options)
    if requirements == "expected":
        kwargs.update(budget_balance=True, ir_outside=outside)
    elif "ir" in kwargs.get("cc_families", ()):
        kwargs.update(ir_outside=outside)
    stochastic = Q3StochasticPricingModel(community, scenarios, **kwargs)
    with gp.Model("SDP", env=env) as model:
        variables = stochastic.build(model)
        model.update()
        prices_vars = [variables.prices[t] for t in stochastic.hours]
        start_time, best, start_obj = time.time(), None, None
        for candidate in starts:
            remaining = 0.4 * time_limit - (time.time() - start_time)   # at most 40 % on warm starts
            if remaining < 30:
                break
            for var, value in zip(prices_vars, candidate):
                var.LB = var.UB = float(value)
            model.Params.TimeLimit = min(90.0, remaining)
            model.Params.MIPGap = 1e-4
            _optimize(model)
            if model.SolCount > 0 and (start_obj is None or model.ObjVal < start_obj):
                start_obj, best = model.ObjVal, model.getAttr("X", model.getVars())
            model.reset()
        for var in prices_vars:
            var.LB, var.UB = -GRB.INFINITY, GRB.INFINITY
        if best is not None:
            model.setAttr("Start", model.getVars(), best)
        warm_time = time.time() - start_time
        model.Params.TimeLimit = max(60.0, time_limit - warm_time)
        model.Params.MIPGap = gap
        _optimize(model)
        if model.SolCount == 0:
            return None, {"status": model.Status, "time_s": warm_time + model.Runtime}
        prices = _values(variables.prices, len(stochastic.hours))
        metrics = stochastic.in_sample_metrics(model, variables)
        metrics["status"] = model.Status
        metrics["start_obj"] = start_obj if start_obj is not None else np.nan
        metrics["time_s"] += warm_time
    return prices, metrics


def central_price_candidates(community, scenarios, env) -> list:
    """Balance duals of the central dispatch C in each in-sample scenario, and their mean.
    C never exceeds the cap, so these prices are natural starts, in particular for the
    chance-constrained cap; with them SDP^E also reached a better solution than from its stored prices."""
    prices = [Q1Model(scenario_community(community, s), "C").solve(env).balance_price_DKK_per_kWh
              for s in scenarios]
    return [np.mean(prices, axis=0)] + prices


def plot_study(rows: list[dict], n: int, tag: str) -> None:
    """Three figures: CVaR beta sweep, epsilon target vs achieved, cost / violation frontier."""
    cvar = [r for r in rows if r["model"].startswith("CVaR") or r["model"] == "E"]
    if len(cvar) > 1:
        beta = [r.get("risk_weight", 0.0) for r in cvar]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True)
        for key, label, style in (("is_cost_mean", "in-sample mean", "o--"), ("oos_cost_mean", "out-of-sample mean", "o-")):
            ax[0].plot(beta, [r[key] for r in cvar], style, label=label)
        for key, label, style in (("is_cost_tail", "in-sample CVaR", "s--"), ("oos_cost_cvar", "out-of-sample CVaR$_{0.9}$", "s-")):
            ax[1].plot(beta, [r[key] for r in cvar], style, label=label)
        ax[0].set_ylabel("community cost [DKK/day]")
        for a in ax:
            a.set_xlabel(r"risk weight $\beta$")
            a.legend(fontsize=8)
            a.grid(alpha=.3)
        ax[0].set_title("expected cost")
        ax[1].set_title("tail cost")
        fig.tight_layout()
        fig.savefig(RESULTS / f"q3_cvar_sweep_N{n}{tag}.png", dpi=200)
        plt.close(fig)

    cc = [r for r in rows if r["model"].startswith("CC_")]
    if cc:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
        for family, marker in (("cap", "o"), ("budget", "s")):
            sub = [r for r in cc if r["model"].startswith(f"CC_{family}")]
            if not sub:
                continue
            key = "exceed_freq" if family == "cap" else "deficit_freq"
            eps = [r["epsilon"] for r in sub]
            ax[0].plot(eps, [r[f"is_{key}"] for r in sub], marker + "--", label=f"{family}: in-sample")
            ax[0].plot(eps, [r[f"oos_{key}"] for r in sub], marker + "-", label=f"{family}: out-of-sample")
            ax[1].plot(eps, [r["oos_cost_mean"] for r in sub], marker + "-", label=f"{family}: out-of-sample mean")
        lim = max(r["epsilon"] for r in cc) * 1.1 + 0.02
        ax[0].plot([0, lim], [0, lim], color="grey", lw=.8, label=r"target $\varepsilon$")
        ax[0].set_xlabel(r"$\varepsilon$")
        ax[0].set_ylabel("violation frequency [-]")
        ax[1].set_xlabel(r"$\varepsilon$")
        ax[1].set_ylabel("community cost [DKK/day]")
        e_row = next((r for r in rows if r["model"] == "E"), None)
        if e_row:
            ax[1].axhline(e_row["oos_cost_mean"], color="grey", ls=":", label=r"$\mathcal{SDP}^E$")
        for a in ax:
            a.legend(fontsize=8)
            a.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(RESULTS / f"q3_cc_sweep_N{n}{tag}.png", dpi=200)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.6))
    for r in rows:
        ax.scatter(r["oos_exceed_freq"], r["oos_cost_mean"], s=25)
        ax.annotate(r["model"], (r["oos_exceed_freq"], r["oos_cost_mean"]), fontsize=6,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("out-of-sample frequency of cap exceedance [-]")
    ax.set_ylabel("out-of-sample mean cost [DKK/day]")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(RESULTS / f"q3_frontier_N{n}{tag}.png", dpi=200)
    plt.close(fig)


def validate(community, args) -> None:
    """Limit case: one scenario at theta = 1. Every variant must give the deterministic objective."""
    variants = [("E", {}), ("CVaR", dict(risk_weight=0.5, alpha=0.8)),
                ("CC_cap", dict(cc_families=("cap",))), ("CCi_cap", dict(cc_families=("cap",), cc_mode="individual")),
                ("CC_budget", dict(cc_families=("budget",)))]
    with gp.Env(params={"OutputFlag": 0}) as env:
        scenarios = draw_scenarios(1, seed=IN_SAMPLE_SEED, quantities=())
        outside = outside_options(community, scenarios, env)
        for name, options in variants:
            _, ins = solve_variant(community, scenarios, outside, options, env, args.time_limit, 1e-6,
                                   args.requirements)
            if "objective" not in ins:
                print(f"{name:<10} no solution (status {ins['status']})")
                continue
            print(f"{name:<10} objective {ins['objective']:10.4f}  cost {ins['cost_mean']:10.4f}  "
                  f"exceedance {ins['exceed_mean_kWh']:.4f} kWh  budget {ins['budget_mean']:.4f}  gap {ins['gap']:.1e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", choices=("cvar", "cc", "ccbudget", "all", "validate"), default="all")
    parser.add_argument("--n", type=int, default=5, help="number of in-sample scenarios N")
    parser.add_argument("--oos", type=int, default=100, help="number of out-of-sample scenarios")
    parser.add_argument("--community", choices=("base", "small"), default="base")
    parser.add_argument("--requirements", choices=("none", "expected"), default="expected",
                        help="budget balance and IR in expectation on top of every variant (SDP^E base)")
    parser.add_argument("--time-limit", type=float, default=1800)
    parser.add_argument("--gap", type=float, default=0.01)
    parser.add_argument("--skip-e", action="store_true", help="do not re-solve SDP^E (already in another table)")
    parser.add_argument("--eps", type=float, nargs="*", default=None,
                        help="only these epsilon values in the cc / ccbudget studies, e.g. --eps 0.2 0.4")
    parser.add_argument("--no-warm-start", action="store_true",
                        help="do not start from results/q3_prices_N<N>.csv, q3_prices_N1.csv and earlier variants")
    args = parser.parse_args()

    RESULTS.mkdir(exist_ok=True)
    community = load_community("base", day="d1")
    if args.community == "small":
        community = small_community(community)
    tag = "" if args.community == "base" else f"_{args.community}"
    tag += "" if args.requirements == "expected" else "_noreq"

    if args.study == "validate":
        validate(community, args)
        return

    rows = []
    with gp.Env(params={"OutputFlag": 0}) as env:
        scenarios = draw_scenarios(args.n, seed=IN_SAMPLE_SEED)
        outside = outside_options(community, scenarios, env)
        oos = draw_scenarios(args.oos, seed=OUT_OF_SAMPLE_SEED)
        oos_outside = outside_options(community, oos, env)
        evaluation = Q3PriceEvaluation(community, oos, oos_outside)

        starts = []
        if not args.no_warm_start:
            for file in (RESULTS / f"q3_prices_N{args.n}.csv", RESULTS / "q3_prices_N1.csv"):
                if file.exists():
                    starts.append(np.loadtxt(file, delimiter=","))
                    print(f"warm-start candidate: {file}")
        if not args.no_warm_start:
            starts = central_price_candidates(community, scenarios, env) + starts
            print(f"warm-start candidates: + {args.n + 1} central-dispatch price vectors (C duals per scenario and mean)")
        solved = []
        grid = model_grid(args.study, args.n)
        if args.skip_e:
            grid = [g for g in grid if g[0] != "E"]
        if args.eps is not None:
            grid = [g for g in grid if "epsilon" not in g[1] or any(abs(g[1]["epsilon"] - e) < 1e-9 for e in args.eps)]
        for name, options in grid:
            label = f"{name}_N{args.n}{tag}"
            start = time.time()
            prices, ins = solve_variant(community, scenarios, outside, options, env,
                                        args.time_limit, args.gap, args.requirements,
                                        starts=starts + solved[-2:])
            if prices is None:
                print(f"{label:<34} no solution (status {ins['status']}: 3 = infeasible, 9 = time limit) "
                      f"after {ins['time_s']:.0f} s")
                continue
            np.savetxt(RESULTS / f"q3_prices_{label}.csv", prices, delimiter=",")
            solved.append(prices)
            out = evaluation.summary(evaluation.evaluate(env, prices))
            tail_key = next(k for k in ins if k.startswith("cost_cvar"))
            row = {"model": name, "N": args.n, "risk_weight": options.get("risk_weight", 0.0),
                   "alpha": options.get("alpha", np.nan), "epsilon": options.get("epsilon", np.nan),
                   "cc_mode": options.get("cc_mode", "joint") if options.get("cc_families") else ""}
            row.update({f"is_{k}": v for k, v in ins.items() if not k.startswith("cost_cvar")})
            row["is_cost_tail"] = ins[tail_key]
            row.update({f"oos_{k}": v for k, v in out.items()})
            rows.append(row)
            print(f"{label:<34} obj {ins['objective']:8.2f} | IS mean {ins['cost_mean']:8.2f} "
                  f"exc {ins['exceed_freq']:.2f} def {ins['deficit_freq']:.2f} | OOS mean {out['cost_mean']:8.2f} "
                  f"CVaR {out['cost_cvar']:8.2f} exc {out['exceed_freq']:.2f} def {out['deficit_freq']:.2f} "
                  f"| start {ins['start_obj']:8.2f} | {ins['time_s']:6.1f} s gap {ins['gap']:.1e} ({time.time() - start:.0f} s incl. eval)")

    if rows:
        if args.skip_e or args.eps is not None:
            tag += "_rerun"            # do not overwrite the full table of the first run
        file = RESULTS / f"q3_risk_{args.study}_N{args.n}{tag}.csv"
        with file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        plot_study(rows, args.n, f"_{args.study}{tag}")
        print(f"\nTable written to {file}")


if __name__ == "__main__":
    main()
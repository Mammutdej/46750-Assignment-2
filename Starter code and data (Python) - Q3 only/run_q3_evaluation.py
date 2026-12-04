import csv
from dataclasses import dataclass
from pathlib import Path

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from run_q1 import Q1Model, _add_meter, _optimize
from run_q3 import draw_scenarios, outside_options, scenario_community
from src.data_loader import CommunityData, load_community

OUT_OF_SAMPLE_SEED = 100
N_OUT_OF_SAMPLE = 100
CVAR_ALPHA = 0.9      # CVaR of the cost = mean of the worst 10% of the scenarios


@dataclass
class ScenarioEvaluation:
    imports: np.ndarray
    exceedance: np.ndarray
    external_cost: float
    penalty: float
    member_payments: dict[str, float]
    member_local_costs: dict[str, float]

    @property
    def cost(self) -> float:
        return self.external_cost + sum(self.member_local_costs.values())

    @property
    def budget(self) -> float:
        return sum(self.member_payments.values()) - self.external_cost


class Q3PriceEvaluation:
    def __init__(self, community: CommunityData, scenarios: list, outside=None, tolerance=1e-6):
        self.community = community
        self.scenarios = scenarios
        self.communities = [scenario_community(community, sc, tag=f"s{k}") for k, sc in enumerate(scenarios)]
        self.central = Q1Model(community, mode="C")
        self.hours = range(len(community.energy_price))
        self.outside = outside
        self.tolerance = tolerance

    def _optimal_member_costs(self, env: gp.Env, community: CommunityData, prices) -> dict[str, float]:
        optimal_costs = {}
        for member in community.members:
            with gp.Model(f"member_{member.consumer_id}", env=env) as model:
                decisions = self.central._add_member(model, member)
                model.update()
                payment = gp.quicksum(float(prices[t]) * decisions.net_demand(t) for t in self.hours)
                model.setObjective(model.getObjective() + payment, GRB.MINIMIZE)
                _optimize(model)
                assert model.Status == GRB.OPTIMAL, f"member {member.consumer_id} is not optimal"
                optimal_costs[member.consumer_id] = model.ObjVal
        return optimal_costs

    def _add_scenario(self, model: gp.Model, prices, community: CommunityData, optimal_costs: dict):
        contract = community.contract

        model.update()
        first_meter_var = model.NumVars
        imports, exports = _add_meter(
            model,
            community.energy_price,
            community.import_tariff,
            community.export_tariff,
            contract.tariff_discount_ratio,
            export_limit=contract.export_capacity_limit_kW,
            cap=contract.capacity_limit_kW,
            penalty_rate=contract.penalty_DKK_per_kWh,
        )

        model.update()
        meter_vars = model.getVars()[first_meter_var:]
        external_cost = gp.LinExpr([var.Obj for var in meter_vars], meter_vars)
        member_variables = {}
        member_payments = {}
        local_costs = {}

        for original, member in zip(self.community.members, community.members):
            name = member.consumer_id
            first_var = model.NumVars
            decisions = self.central._add_member(model, member)
            model.update()

            variables = model.getVars()[first_var:]
            local_cost = gp.LinExpr([var.Obj for var in variables], variables)
            payment = gp.quicksum(float(prices[t]) * decisions.net_demand(t) for t in self.hours)

            # Only schedules that are optimal for the member at the posted prices.
            model.addConstr(local_cost + payment <= optimal_costs[name] + self.tolerance,
                            name=f"optimal_for_{name}")

            member_variables[original.consumer_id] = decisions
            member_payments[original.consumer_id] = payment
            local_costs[original.consumer_id] = local_cost
            model.update()

        model.addConstrs(
            (
                imports[t] - exports[t]
                == gp.quicksum(v.net_demand(t) for v in member_variables.values())
                for t in self.hours
            ),
            name=f"community_balance_{community.members[0].consumer_id}",
        )
        return imports, external_cost, member_payments, local_costs

    def evaluate(self, env: gp.Env, prices) -> list[ScenarioEvaluation]:
        evaluations = []
        for community in self.communities:
            optimal_costs = self._optimal_member_costs(env, community, prices)
            with gp.Model("community_optimistic", env=env) as model:
                imports, external_cost, payments, local_costs = self._add_scenario(
                    model, prices, community, optimal_costs)
                model.setObjective(external_cost + gp.quicksum(local_costs.values()), GRB.MINIMIZE)
                _optimize(model)
                assert model.Status == GRB.OPTIMAL, "community evaluation is not optimal"

                contract = community.contract
                imported = np.array([imports[t].X for t in self.hours])
                exceedance = np.maximum(imported - contract.capacity_limit_kW, 0.0)
                evaluations.append(ScenarioEvaluation(
                    imports=imported,
                    exceedance=exceedance,
                    external_cost=external_cost.getValue(),
                    penalty=float(contract.penalty_DKK_per_kWh * exceedance.sum()),
                    member_payments={n: p.getValue() for n, p in payments.items()},
                    member_local_costs={n: c.getValue() for n, c in local_costs.items()},
                ))
        return evaluations

    def summary(self, evaluations: list[ScenarioEvaluation]) -> dict:
        tol = self.tolerance
        cost = np.array([e.cost for e in evaluations])
        exceed = np.array([e.exceedance.sum() for e in evaluations])
        budget = np.array([e.budget for e in evaluations])
        worst = np.sort(cost)[::-1][: max(1, int(np.ceil((1 - CVAR_ALPHA) * len(cost))))]
        summary = {
            "cost_mean": cost.mean(), "cost_p5": np.quantile(cost, 0.05),
            "cost_p50": np.median(cost), "cost_p95": np.quantile(cost, 0.95),
            "cost_max": cost.max(), "cost_cvar": worst.mean(),
            "penalty_mean": np.mean([e.penalty for e in evaluations]),
            "exceed_freq": float(np.mean(exceed > tol)),
            "exceed_mean_kWh": exceed.mean(), "exceed_max_kWh": exceed.max(),
            "budget_mean": budget.mean(), "deficit_freq": float(np.mean(budget < -tol)),
            "budget_worst": budget.min(),
        }
        if self.outside is not None:
            # Loss against the outside option min(R, I) of the realized scenario (positive = member loses).
            loss = np.array([
                [e.member_payments[n] + e.member_local_costs[n] - outside[n]
                 for n in e.member_payments]
                for e, outside in zip(evaluations, self.outside)
            ])
            summary["ir_loss_freq"] = float(np.mean(loss > tol))
            summary["ir_loss_mean_when_loss"] = float(loss[loss > tol].mean()) if (loss > tol).any() else 0.0
        return summary


def main():
    community = load_community("base", day="d1")
    results = Path("results")

    with gp.Env(params={"OutputFlag": 0, "FeasibilityTol": 1e-9, "OptimalityTol": 1e-9}) as env:
        # Validation: the deterministic prices at theta = 1 must reproduce the Q2 cost, 372.16 DKK/day.
        theta_one = draw_scenarios(1, seed=1, quantities=())
        baseline = np.loadtxt(results / "q3_prices_N1.csv", delimiter=",")
        check = Q3PriceEvaluation(community, theta_one).evaluate(env, baseline)[0]
        print(f"Validation, N1 prices at theta = 1: cost {check.cost:.4f} (expect 372.16), "
              f"exceedance {check.exceedance.sum():.4f} kWh, budget {check.budget:.2f}")

        scenarios = draw_scenarios(N_OUT_OF_SAMPLE, seed=OUT_OF_SAMPLE_SEED)
        outside = outside_options(community, scenarios, env)
        evaluation = Q3PriceEvaluation(community, scenarios, outside)

        for file in sorted(results.glob("q3_prices_*.csv")):
            model_name = file.stem.removeprefix("q3_prices_")
            prices = np.loadtxt(file, delimiter=",")
            evaluations = evaluation.evaluate(env, prices)

            print(f"\n{model_name} on {len(evaluations)} out-of-sample scenarios (seed {OUT_OF_SAMPLE_SEED})")
            for key, value in evaluation.summary(evaluations).items():
                print(f"  {key:<24} {value:10.4f}")

            with (results / f"q3_eval_{model_name}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["scenario", "cost", "external_cost", "penalty", "local_cost",
                                 "exceedance_kWh", "peak_import_kW", "budget"])
                for k, e in enumerate(evaluations):
                    writer.writerow([k, e.cost, e.external_cost, e.penalty,
                                     sum(e.member_local_costs.values()),
                                     e.exceedance.sum(), e.imports.max(), e.budget])


if __name__ == "__main__":
    main()
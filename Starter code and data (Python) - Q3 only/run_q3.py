from dataclasses import dataclass, replace

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from run_q1 import Q1Model, Q1Result, _add_meter, _meter_flows, _optimize, _values
from src.data_loader import CommunityData, load_community
from src.scenario_generation import load_json, day_data, draw_preference_scenarios


#scenarios for Q3
def draw_scenarios(n: int, seed: int, quantities=("profile",), day: str = "d1"):
    app = load_json("appliance_params.json")
    com = load_json("params_community_base.json")
    pref = load_json("preference_uncertainty_params.json")
    week, bus = load_json("weekly_profiles.json"), load_json("bus_params.json")
    app_day, _ = day_data(app, bus, week, day)
    return draw_preference_scenarios(app_day, com, pref, n=n, seed=seed, quantities=quantities)


def scenario_community(base: CommunityData, scenario: dict, tag: str | None = None) -> CommunityData:
    members = []
    for m in base.members:
        cid = m.consumer_id
        rho = m.reference_load / m.load_max_kWh
        reference = m.load_max_kWh * rho ** scenario["theta"]["profile"][cid]
        d = m.max_hourly_deviation_kWh
        members.append(replace(
            m,
            consumer_id=cid if tag is None else f"{cid}_{tag}",
            reference_load=reference,
            min_daily_energy_kWh=float(reference.sum()),
            linear_disutility=m.linear_disutility * scenario["theta"]["cL"][cid],
            load_upper_kWh=np.minimum(m.load_max_kWh, reference + d),
            load_lower_kWh=np.maximum(m.load_min_kWh, reference - d),
        ))
    return replace(base, members=members)


def outside_options(base: CommunityData, scenarios: list, env: gp.Env) -> list[dict]:
    options = []
    for scenario in scenarios:
        community = scenario_community(base, scenario)
        cost_R = Q1Model(community, "R").solve(env)
        cost_I = Q1Model(community, "I").solve(env)
        options.append({
            name: min(cost_R.members[name].cost_DKK, cost_I.members[name].cost_DKK)
            for name in cost_R.members
        })
    return options


@dataclass
class ScenarioVariables:
    imports: gp.tupledict
    exports: gp.tupledict
    member_variables: dict
    member_payments: dict[str, gp.LinExpr]
    member_local_costs: dict[str, gp.LinExpr]
    external_cost: gp.LinExpr


@dataclass
class StochasticPricingVariables:
    prices: gp.tupledict
    scenarios: list[ScenarioVariables]
    costs: list[gp.LinExpr]
    ir_slacks: dict


class Q3StochasticPricingModel:
    def __init__(self, community: CommunityData, scenarios: list, budget_balance=False,
                 ir_outside=None, ir_weight=1e3, risk_weight=0.0, alpha=0.9):
        self.community = community
        self.scenarios = scenarios
        self.probabilities = [sc["probability"] for sc in scenarios]
        self.communities = [scenario_community(community, sc, tag=f"s{k}") for k, sc in enumerate(scenarios)]
        self.central = Q1Model(community, mode="C")
        self.hours = range(len(community.energy_price))
        self.budget_balance = budget_balance
        self.ir_outside = ir_outside
        self.ir_weight = ir_weight
        self.risk_weight = risk_weight
        self.alpha = alpha

    def _add_scenario(self, model: gp.Model, prices, community: CommunityData) -> ScenarioVariables:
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
            first_row = model.NumConstrs
            decisions = self.central._add_member(model, member)
            model.update()

            variables = model.getVars()[first_var:]
            rows = model.getConstrs()[first_row:]
            local_cost = gp.LinExpr([var.Obj for var in variables], variables)

            stationarity = {var.index: gp.LinExpr(var.Obj) for var in variables}
            for t in self.hours:
                net = decisions.net_demand(t)
                for k in range(net.size()):
                    stationarity[net.getVar(k).index] += net.getCoeff(k) * prices[t]

            dual_value = gp.LinExpr()

            def add_dual(lhs, rhs, label, equality):
                multiplier = model.addVar(
                    lb=-GRB.INFINITY if equality else 0,
                    name=f"dual_{name}_{label}",
                )
                dual_value.addTerms(-rhs, multiplier)
                for k in range(lhs.size()):
                    stationarity[lhs.getVar(k).index] += lhs.getCoeff(k) * multiplier

                if not equality:
                    active = model.addVar(vtype=GRB.BINARY, name=f"active_{name}_{label}")
                    model.addGenConstrIndicator(active, 0, multiplier == 0)
                    model.addGenConstrIndicator(active, 1, lhs == rhs)

            for row in rows:
                sign = -1 if row.Sense == GRB.GREATER_EQUAL else 1
                add_dual(sign * model.getRow(row), sign * row.RHS,
                         row.ConstrName, row.Sense == GRB.EQUAL)

            for var in variables:
                if var.LB == var.UB:
                    add_dual(gp.LinExpr(var), var.LB,
                             f"{var.VarName}_fixed", True)
                else:
                    if var.LB > -GRB.INFINITY:
                        add_dual(-gp.LinExpr(var), -var.LB,
                                 f"{var.VarName}_lower", False)
                    if var.UB < GRB.INFINITY:
                        add_dual(gp.LinExpr(var), var.UB,
                                 f"{var.VarName}_upper", False)
                model.addConstr(stationarity[var.index] == 0,
                                name=f"stationarity_{var.VarName}")

            member_variables[original.consumer_id] = decisions
            member_payments[original.consumer_id] = dual_value - local_cost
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
        return ScenarioVariables(imports, exports, member_variables, member_payments,
                                 local_costs, external_cost)

    def build(self, model: gp.Model) -> StochasticPricingVariables:
        prices = model.addVars(self.hours, lb=-GRB.INFINITY, name="price")
        scenarios = [self._add_scenario(model, prices, community) for community in self.communities]
        costs = [s.external_cost + gp.quicksum(s.member_local_costs.values()) for s in scenarios]
        probabilities = self.probabilities

        objective = gp.quicksum(p * c for p, c in zip(probabilities, costs))
        if self.risk_weight > 0:
            eta = model.addVar(lb=-GRB.INFINITY, name="cvar_eta")
            excess = model.addVars(len(scenarios), lb=0.0, name="cvar_excess")
            model.addConstrs((excess[k] >= costs[k] - eta for k in range(len(scenarios))), name="cvar")
            cvar = eta + gp.quicksum(p * excess[k] for k, p in enumerate(probabilities)) / (1 - self.alpha)
            objective = (1 - self.risk_weight) * objective + self.risk_weight * cvar

        if self.budget_balance:
            model.addConstr(
                gp.quicksum(
                    p * (gp.quicksum(s.member_payments.values()) - s.external_cost)
                    for p, s in zip(probabilities, scenarios)
                ) == 0,
                name="budget_balance_expected",
            )

        slacks = {}
        if self.ir_outside is not None:
            for member in self.community.members:
                name = member.consumer_id
                slacks[name] = model.addVar(lb=0.0, name=f"ir_slack_{name}")
                model.addConstr(
                    gp.quicksum(
                        p * (s.member_payments[name] + s.member_local_costs[name])
                        for p, s in zip(probabilities, scenarios)
                    )
                    <= sum(p * outside[name] for p, outside in zip(probabilities, self.ir_outside))
                    + slacks[name],
                    name=f"ir_expected_{name}",
                )
            objective = objective + self.ir_weight * gp.quicksum(slacks.values())

        model.setObjective(objective, GRB.MINIMIZE)
        return StochasticPricingVariables(prices, scenarios, costs, slacks)

    def result(self, variables: StochasticPricingVariables, k: int) -> Q1Result:
        """The Q2 result of scenario k."""
        scenario, community = variables.scenarios[k], self.communities[k]
        schedules = {
            original.consumer_id: self.central._member_schedule(
                member, scenario.member_variables[original.consumer_id])
            for original, member in zip(self.community.members, community.members)
        }
        imports, exports = _meter_flows(scenario.imports, scenario.exports, len(self.hours))
        contract = community.contract
        excess = np.maximum(imports - contract.capacity_limit_kW, 0.0)
        penalty = float(contract.penalty_DKK_per_kWh * excess.sum())
        return Q1Result(
            schedules, imports, excess, exports,
            shared_grid_cost_DKK=scenario.external_cost.getValue() - penalty,
            shared_penalty_DKK=penalty,
        )


def main():
    community = load_community("base", day="d1")

    with gp.Env(params={"OutputFlag": 0}) as env:
    # Validation: one scenario at theta = 1 must give the deterministic DP from Q2
        for n, quantities, gap in ((1, (), 1e-8), (10, ("profile",), 1e-4)):
            scenarios = draw_scenarios(n, seed=1, quantities=quantities)
            stochastic = Q3StochasticPricingModel(community, scenarios)
            with gp.Model("SDP_E", env=env) as model:
                variables = stochastic.build(model)
                model.Params.MIPGap = gap
                model.Params.TimeLimit = 3600
                _optimize(model)

                prices = _values(variables.prices, len(stochastic.hours))
                print(f"\nN = {n}: expected cost {model.ObjVal:.4f} DKK/day, "
                      f"gap {model.MIPGap:.2e}, time {model.Runtime:.1f} s, "
                      f"binaries {model.NumBinVars}, variables {model.NumVars}")
                for k in range(n):
                    result = stochastic.result(variables, k)
                    print(f"  scenario {k}: cost {result.summary()['Total cost [DKK]']:.2f}, "
                          f"peak import {result.feeder_import_kW.max():.2f} kW, "
                          f"exceedance {result.feeder_exceedance_kW.sum():.2f} kWh")
                print("  prices:", np.round(prices, 3))
                np.savetxt(f"results/q3_prices_N{n}.csv", prices, delimiter=",")


if __name__ == "__main__":
    main()
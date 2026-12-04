from dataclasses import dataclass, replace

import gurobipy as gp
from pathlib import Path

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
    exceedance: list = None          # 24 exceedance variables [kW] of this scenario

    @property
    def budget(self) -> gp.LinExpr:
        """Manager's budget in this scenario [DKK]: payments collected minus cost at the meter."""
        return gp.quicksum(self.member_payments.values()) - self.external_cost


@dataclass
class StochasticPricingVariables:
    prices: gp.tupledict
    scenarios: list[ScenarioVariables]
    costs: list[gp.LinExpr]
    ir_slacks: dict
    cvar_eta: gp.Var | None = None       # value-at-risk of the community cost (CVaR auxiliary)
    cc_violated: dict | None = None      # binaries z_s (joint) or z_(s,t) (individual) of SDP^CC


class Q3StochasticPricingModel:
    """Stochastic pricing models SDP^x as one parametrized class.

    Switches (all off = SDP^E, the risk-neutral model with the requirements in expectation):
      budget_balance  expected budget of the manager equal to zero (SDP^E requirement).
      ir_outside      list (per scenario) of {member: outside-option cost}; individual
                      rationality in expectation, softened with slacks weighted by ir_weight.
      risk_weight     beta in [0, 1]: objective (1 - beta) E[cost] + beta CVaR_alpha[cost]  (SDP^CVaR).
      alpha           CVaR confidence level in [0, 1): CVaR_alpha is the mean of the worst
                      (1 - alpha) share of the scenarios. The report writes the tail share,
                      i.e. report alpha = 1 - code alpha (code 0.8 = report 0.2; code 0 = report 1). With N equiprobable scenarios and
                      (1 - alpha) N <= 1 the CVaR equals the worst in-sample cost.
      tail_bound      Variation 2 (SDP^tail): CVaR_alpha of the exceedance penalty <= tail_bound [DKK];
                      None = off.
      cc_families     subset of {"cap", "budget", "ir"}: constraints imposed per scenario,
                      allowed to fail with probability at most epsilon  (SDP^CC).
                        cap    exceedance_{t,s} = 0 for every hour
                        budget budget_s >= 0 (no deficit for the manager)
                        ir     cost_{i,s} <= outside_{i,s} for every member (needs ir_outside)
      epsilon         violation probability of the chance constraint (0 = every in-sample scenario).
      cc_mode         "joint": one binary per scenario covers all hours/members/families;
                      "individual": one binary per (scenario, hour), cap only, sum_s p_s z_st <= eps per hour.
    """

    def __init__(self, community: CommunityData, scenarios: list, budget_balance=False,
                 ir_outside=None, ir_weight=1e3, risk_weight=0.0, alpha=0.9,
                 cc_families=(), epsilon=0.0, cc_mode="joint", tail_bound=None):
        if not 0.0 <= risk_weight <= 1.0:
            raise ValueError("risk_weight must lie in [0, 1].")
        if not 0.0 <= alpha < 1.0:
            raise ValueError("alpha is a confidence level in [0, 1), e.g. 0.8 (tail share 0.2); 0 = whole distribution.")
        unknown = set(cc_families) - {"cap", "budget", "ir"}
        if unknown:
            raise ValueError(f"unknown chance-constrained families {unknown}")
        if "ir" in cc_families and ir_outside is None:
            raise ValueError("the IR chance constraint needs ir_outside.")
        if cc_mode not in ("joint", "individual"):
            raise ValueError("cc_mode is 'joint' or 'individual'.")
        if cc_mode == "individual" and set(cc_families) != {"cap"}:
            raise ValueError("the individual chance constraint is implemented for the cap only.")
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
        self.cc_families = tuple(cc_families)
        self.epsilon = epsilon
        self.cc_mode = cc_mode
        self.tail_bound = tail_bound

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
        # _add_meter creates import, export, then exceedance (24 each) - keep the exceedance for SDP^CC.
        n = len(self.hours)
        exceedance = meter_vars[2 * n:3 * n]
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
                                 local_costs, external_cost, exceedance)

    def build(self, model: gp.Model) -> StochasticPricingVariables:
        prices = model.addVars(self.hours, lb=-GRB.INFINITY, name="price")
        scenarios = [self._add_scenario(model, prices, community) for community in self.communities]
        costs = [s.external_cost + gp.quicksum(s.member_local_costs.values()) for s in scenarios]
        probabilities = self.probabilities

        objective = gp.quicksum(p * c for p, c in zip(probabilities, costs))
        eta = None
        if self.risk_weight > 0:
            # Rockafellar-Uryasev: CVaR_alpha = min_eta  eta + E[(cost - eta)^+] / (1 - alpha).
            eta = model.addVar(lb=-GRB.INFINITY, name="cvar_eta")
            excess = model.addVars(len(scenarios), lb=0.0, name="cvar_excess")
            model.addConstrs((excess[k] >= costs[k] - eta for k in range(len(scenarios))), name="cvar")
            cvar = eta + gp.quicksum(p * excess[k] for k, p in enumerate(probabilities)) / (1 - self.alpha)
            objective = (1 - self.risk_weight) * objective + self.risk_weight * cvar

        if self.tail_bound is not None:                       # Variation 2: CVaR of the penalty <= bound
            contract = self.community.contract
            cap = np.broadcast_to(contract.capacity_limit_kW, (len(self.hours),))
            zeta_phi = model.addVar(lb=-GRB.INFINITY, name="tail_var")
            tail_excess = model.addVars(len(scenarios), lb=0.0, name="tail_excess")
            for k, s in enumerate(scenarios):
                over = model.addVars(self.hours, lb=0.0, name=f"tail_over_s{k}")
                model.addConstrs((over[t] >= s.imports[t] - cap[t] for t in self.hours))
                penalty = contract.penalty_DKK_per_kWh * over.sum()
                model.addConstr(tail_excess[k] >= penalty - zeta_phi, name=f"tail_s{k}")
            model.addConstr(zeta_phi + gp.quicksum(p * tail_excess[k] for k, p in enumerate(probabilities))
                            / (1 - self.alpha) <= self.tail_bound, name="tail_bound")

        violated = self._add_chance_constraint(model, scenarios) if self.cc_families else None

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
        return StochasticPricingVariables(prices, scenarios, costs, slacks, eta, violated)

    def _add_chance_constraint(self, model: gp.Model, scenarios: list[ScenarioVariables]) -> dict:
        """Scenario approximation of the chance constraint (Luedtke-Ahmed sample approximation).

        z = 1 lets the constraints of that scenario (or scenario-hour) fail; indicator
        constraints enforce them when z = 0, so no big-M has to be tuned. The knapsack
        sum_s p_s z_s <= epsilon bounds the in-sample violation probability.
        """
        probabilities = self.probabilities
        hours = list(self.hours)
        if self.cc_mode == "individual":
            z = model.addVars(len(scenarios), len(hours), vtype=GRB.BINARY, name="cc_violated")
            for k, s in enumerate(scenarios):
                for t in hours:
                    model.addGenConstrIndicator(z[k, t], 0, s.exceedance[t] <= 0.0,
                                                name=f"cc_cap_{k}_{t}")
            model.addConstrs(
                (gp.quicksum(p * z[k, t] for k, p in enumerate(probabilities)) <= self.epsilon + 1e-9
                 for t in hours), name="cc_probability")
            return dict(z)

        z = model.addVars(len(scenarios), vtype=GRB.BINARY, name="cc_violated")
        for k, s in enumerate(scenarios):
            if "cap" in self.cc_families:
                for t in hours:
                    model.addGenConstrIndicator(z[k], 0, s.exceedance[t] <= 0.0, name=f"cc_cap_{k}_{t}")
            if "budget" in self.cc_families:
                model.addGenConstrIndicator(z[k], 0, s.budget >= 0.0, name=f"cc_budget_{k}")
            if "ir" in self.cc_families:
                for member in self.community.members:
                    name = member.consumer_id
                    model.addGenConstrIndicator(
                        z[k], 0,
                        s.member_payments[name] + s.member_local_costs[name] <= self.ir_outside[k][name],
                        name=f"cc_ir_{k}_{name}")
        model.addConstr(gp.quicksum(p * z[k] for k, p in enumerate(probabilities)) <= self.epsilon + 1e-9,
                        name="cc_probability")
        return dict(z)

    def in_sample_metrics(self, model: gp.Model, variables: StochasticPricingVariables,
                          tolerance: float = 1e-6) -> dict:
        """In-sample (targeted) values of the solved model: objective, cost distribution,
        exceedance and budget per scenario, solver statistics."""
        cost = np.array([c.getValue() for c in variables.costs])
        exceed = np.array([sum(v.X for v in s.exceedance) for s in variables.scenarios])
        budget = np.array([s.budget.getValue() for s in variables.scenarios])
        p = np.array(self.probabilities)
        order = np.argsort(cost)[::-1]                 # worst first
        tail, acc, cvar = 1 - self.alpha, 0.0, 0.0     # discrete CVaR with fractional atoms
        for k in order:
            w = min(p[k], tail - acc)
            if w <= 0:
                break
            cvar += w * cost[k]
            acc += w
        metrics = {
            "objective": model.ObjVal, "cost_mean": float(p @ cost), "cost_max": cost.max(),
            f"cost_cvar{self.alpha:g}": cvar / tail,
            "exceed_freq": float(p @ (exceed > tolerance)), "exceed_mean_kWh": float(p @ exceed),
            "budget_mean": float(p @ budget), "deficit_freq": float(p @ (budget < -tolerance)),
            "ir_slack_sum": float(sum(v.X for v in variables.ir_slacks.values())),
            "time_s": model.Runtime, "gap": model.MIPGap if model.IsMIP else 0.0,
            "variables": model.NumVars, "binaries": model.NumBinVars,
            "constraints": model.NumConstrs, "indicators": model.NumGenConstrs,
        }
        if self.ir_outside is not None:
            loss = np.array([[s.member_payments[n].getValue() + s.member_local_costs[n].getValue()
                              - self.ir_outside[k][n] for n in s.member_payments]
                             for k, s in enumerate(variables.scenarios)])
            metrics["ir_loss_freq"] = float(np.mean(loss > tolerance))
        return metrics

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
        scenarios = draw_scenarios(1, seed=1, quantities=())

        # 1) CVaR: with one scenario, beta must not change the cost (cap only)
        for beta in (0.0, 0.5):
            stochastic = Q3StochasticPricingModel(community, scenarios, risk_weight=beta, alpha=0.0)
            with gp.Model("SDP_CVaR", env=env) as model:
                variables = stochastic.build(model)
                model.Params.MIPGap = 1e-8
                _optimize(model)
                cost = sum(p * c.getValue() for p, c in zip(stochastic.probabilities, variables.costs))
                print(f"CVaR beta {beta}: objective {model.ObjVal:.4f}, cost {cost:.4f}, time {model.Runtime:.0f} s")

        # 2) budget balance + IR: weighted start, then slack first, cost second
        outside = outside_options(community, scenarios, env)
        stochastic = Q3StochasticPricingModel(community, scenarios, budget_balance=True, ir_outside=outside)
        with gp.Model("SDP_E", env=env) as model:
            variables = stochastic.build(model)
            total_slack = gp.quicksum(variables.ir_slacks.values())
            cost = gp.quicksum(p * c for p, c in zip(stochastic.probabilities, variables.costs))
            model.Params.MIPGap = 1e-4
            model.Params.TimeLimit = 300

            _optimize(model)                                   # stage 0: weighted objective (gamma = 1000)
            if model.SolCount == 0:
                return
            print(f"stage 0: slack {total_slack.getValue():.3f}, cost {cost.getValue():.4f}, time {model.Runtime:.0f} s")

            for v in model.getVars():                          # start stage 1 from stage 0
                v.Start = v.X
            model.setObjective(total_slack, gp.GRB.MINIMIZE)   # stage 1: slack only
            _optimize(model)
            best = total_slack.getValue()
            print(f"stage 1: slack {best:.3f}, bound {model.ObjBound:.3f}, time {model.Runtime:.0f} s")

            for v in model.getVars():                          # start stage 2 from stage 1
                v.Start = v.X
            model.addConstr(total_slack <= best + 1e-6)
            model.setObjective(cost, gp.GRB.MINIMIZE)          # stage 2: cost, slack fixed
            _optimize(model)
            print(f"stage 2: cost {cost.getValue():.4f}, bound {model.ObjBound:.4f}, gap {model.MIPGap:.2e}, time {model.Runtime:.0f} s")
            print("  blocking members:", {k: round(v.X, 3) for k, v in variables.ir_slacks.items() if v.X > 1e-6})

            prices = _values(variables.prices, len(stochastic.hours))
            print("  prices:", np.round(prices, 3))
            Path("results").mkdir(exist_ok=True)
            np.savetxt("results/q3_prices_baseline_N1.csv", prices, delimiter=",")
            
def validate():
    """Base case (N = 1, theta = 1): every model must reduce to a known result."""
    community = load_community("base", day="d1")
    with gp.Env(params={"OutputFlag": 0}) as env:
        scenarios = draw_scenarios(1, seed=1, quantities=())
        cases = {
            "cap only":       {},
            "budget balance": {"budget_balance": True},
            "CVaR beta=0.5":  {"risk_weight": 0.5, "alpha": 0.0},
            "tail bound inf": {"tail_bound": 1e9, "alpha": 0.0},
            "CC cap eps=0":   {"cc_families": ("cap",), "epsilon": 0.0},
        }
        for label, options in cases.items():
            stochastic = Q3StochasticPricingModel(community, scenarios, **options)
            with gp.Model("validation", env=env) as model:
                variables = stochastic.build(model)
                model.Params.MIPGap = 1e-8
                _optimize(model)
                print(f"{label:15s} cost {model.ObjVal:.4f}, variables {model.NumVars}, time {model.Runtime:.0f} s")
                if label == "cap only":                       # deterministic DP prices (baseline, warm start)
                    Path("results").mkdir(exist_ok=True)
                    np.savetxt("results/q3_prices_N1.csv", _values(variables.prices, len(stochastic.hours)),
                               delimiter=",")

                
if __name__ == "__main__":
    import sys
    # python run_q3.py             -> CVaR check and baseline with budget balance + IR (3 stages)
    # python run_q3.py --validate  -> validation table (N = 1, theta = 1), writes results/q3_prices_N1.csv
    validate() if "--validate" in sys.argv else main()

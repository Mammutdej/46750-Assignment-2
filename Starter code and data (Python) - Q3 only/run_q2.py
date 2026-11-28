from dataclasses import dataclass

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from run_q1 import Q1Model, Q1Result, _add_meter, _meter_flows, _optimize, _values
from src.data_loader import CommunityData, load_community


@dataclass
class PricingVariables:
    prices: gp.tupledict
    imports: gp.tupledict
    exports: gp.tupledict
    member_variables: dict
    member_payments: dict[str, gp.LinExpr]
    external_cost: gp.LinExpr


class Q2PricingModel:
    def __init__(self, community: CommunityData):
        self.community = community
        self.central = Q1Model(community, mode="C")
        self.hours = range(len(community.energy_price))

    def build(self, model: gp.Model) -> PricingVariables:
        community = self.community
        contract = community.contract

        prices = model.addVars(self.hours, lb=-GRB.INFINITY, name="price")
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
        external_cost = model.getObjective()
        member_variables = {}
        member_payments = {}
        local_costs = []

        for member in community.members:
            name = member.consumer_id
            first_var = model.NumVars
            first_row = model.NumConstrs
            decisions = self.central._add_member(model, member)
            model.update()

            variables = model.getVars()[first_var:]
            rows = model.getConstrs()[first_row:]
            local_cost = gp.LinExpr([var.Obj for var in variables], variables)
            local_costs.append(local_cost)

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

            member_variables[name] = decisions
            member_payments[name] = dual_value - local_cost
            model.update()

        model.addConstrs(
            (
                imports[t] - exports[t]
                == gp.quicksum(v.net_demand(t) for v in member_variables.values())
                for t in self.hours
            ),
            name="community_balance",
        )
        model.setObjective(
            external_cost + gp.quicksum(local_costs),
            GRB.MINIMIZE,
        )

        return PricingVariables(
            prices,
            imports,
            exports,
            member_variables,
            member_payments,
            external_cost,
        )

    def result(self, variables: PricingVariables) -> Q1Result:
        schedules = {
            member.consumer_id: self.central._member_schedule(
                member,
                variables.member_variables[member.consumer_id],
            )
            for member in self.community.members
        }
        imports, exports = _meter_flows(
            variables.imports,
            variables.exports,
            len(self.hours),
        )
        contract = self.community.contract
        excess = np.maximum(imports - contract.capacity_limit_kW, 0.0)
        penalty = float(contract.penalty_DKK_per_kWh * excess.sum())

        return Q1Result(
            schedules,
            imports,
            excess,
            exports,
            shared_grid_cost_DKK=variables.external_cost.getValue() - penalty,
            shared_penalty_DKK=penalty,
        )


def main():
    community = load_community("base", day="d1")
    pricing = Q2PricingModel(community)

    with gp.Env(params={"OutputFlag": 0}) as env:
        with gp.Model("DP_cap_only", env=env) as model:
            variables = pricing.build(model)
            model.Params.MIPGap = 1e-8
            _optimize(model)

            result = pricing.result(variables)
            prices = _values(variables.prices, len(pricing.hours))
            payments = {
                name: expression.getValue()
                for name, expression in variables.member_payments.items()
            }
            external_cost = variables.external_cost.getValue()

    print(f"Community cost [DKK/day]: {result.summary()['Total cost [DKK]']:.2f}")
    print(f"Peak feeder import [kW]: {result.feeder_import_kW.max():.2f}")
    print(f"Feeder exceedance [kWh/day]: {result.feeder_exceedance_kW.sum():.2f}")
    print(f"Manager budget [DKK/day]: {sum(payments.values()) - external_cost:.2f}")
    print("\nHour    Posted price [DKK/kWh]      Import [kW]      Export [kW]")
    for t in pricing.hours:
        print(
            f"{t:02d}:00   {prices[t]:>22.4f}"
            f"{result.feeder_import_kW[t]:>17.3f}"
            f"{result.feeder_export_kW[t]:>17.3f}"
        )


if __name__ == "__main__":
    main()

"""Compare the Q1 reference, individual and community cases on day d1."""

from dataclasses import dataclass

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from src.data_loader import CommunityData, InputData, load_community


@dataclass
class MemberSchedule:
    """Meter flows in R/I, or the two sides of signed internal exchange in C.

    cost_DKK includes the member's own grid bill and penalty in R/I.
    In C it gives the local PV and disutility costs before settlement.
    """

    grid_import_kW: np.ndarray
    grid_export_kW: np.ndarray
    load_kW: np.ndarray
    pv_kW: np.ndarray
    deviation_kW: np.ndarray
    charge_kW: np.ndarray
    discharge_kW: np.ndarray
    soc_kWh: np.ndarray
    cost_DKK: float
    penalized_import_kWh: float
    penalty_DKK: float

    @property
    def net_import_kW(self) -> np.ndarray:
        return self.grid_import_kW - self.grid_export_kW


@dataclass
class Q1Result:
    members: dict[str, MemberSchedule]
    feeder_import_kW: np.ndarray
    feeder_exceedance_kW: np.ndarray
    feeder_export_kW: np.ndarray
    shared_grid_cost_DKK: float = 0.0
    shared_penalty_DKK: float = 0.0
    balance_price_DKK_per_kWh: np.ndarray | None = None

    def summary(self) -> dict[str, float]:
        # All intervals are one hour long.
        return {
            "Total cost [DKK]": self.shared_grid_cost_DKK + self.shared_penalty_DKK
            + sum(s.cost_DKK for s in self.members.values()),
            "Grid import [kWh]": self.feeder_import_kW.sum(),
            "Grid export [kWh]": self.feeder_export_kW.sum(),
            "Peak feeder import [kW]": self.feeder_import_kW.max(),
            "Maximum feeder exceedance [kW]": self.feeder_exceedance_kW.max(),
            "Hours above feeder cap": np.count_nonzero(self.feeder_exceedance_kW > 1e-7),
            "Feeder exceedance [kWh]": self.feeder_exceedance_kW.sum(),
            "Penalized individual import [kWh]": sum(
                s.penalized_import_kWh for s in self.members.values()
            ),
            "Total penalties [DKK]": self.shared_penalty_DKK
            + sum(s.penalty_DKK for s in self.members.values()),
        }


@dataclass
class _MemberVariables:
    load: gp.tupledict
    deviation: gp.tupledict
    pv: gp.tupledict | dict
    charge: gp.tupledict | dict
    discharge: gp.tupledict | dict
    soc: gp.tupledict | dict

    def net_demand(self, t: int) -> gp.LinExpr:
        return (
            self.load[t] + self.charge.get(t, 0.0)
            - self.pv.get(t, 0.0) - self.discharge.get(t, 0.0)
        )


def _values(variables, n_hours: int) -> np.ndarray:
    """Return the hourly solution, or zero for an asset the member lacks."""
    if not variables:
        return np.zeros(n_hours)
    return np.array([variables[t].X for t in range(n_hours)])


def _add_meter(
    model, energy_price, import_tariff, export_tariff, discount,
    *, import_limit=None, export_limit=None, cap=None, penalty_rate=0.0,
):
    n_hours = len(energy_price)
    hours = range(n_hours)
    tariff_factor = 1 - discount
    # Export is a credit at the energy price, less the export tariff.
    imports = model.addVars(
        n_hours, ub=GRB.INFINITY if import_limit is None else import_limit,
        obj=(energy_price + tariff_factor * import_tariff).tolist(), name="import",
    )
    exports = model.addVars(
        n_hours, ub=GRB.INFINITY if export_limit is None else export_limit,
        obj=(-energy_price + tariff_factor * export_tariff).tolist(), name="export",
    )
    if cap is not None:
        exceedance = model.addVars(n_hours, obj=penalty_rate, name="exceedance")
        model.addConstrs(
            (imports[t] - exceedance[t] <= float(cap[t]) for t in hours), name="import_cap"
        )
    return imports, exports


def _meter_flows(imports, exports, n_hours: int) -> tuple[np.ndarray, np.ndarray]:
    # At a 100% discount, opposite flows through the same meter can tie in cost.
    # Cancel them so reported metered power reflects the physical exchange.
    net = _values(imports, n_hours) - _values(exports, n_hours)
    return np.maximum(net, 0.0), np.maximum(-net, 0.0)


def _optimize(model) -> None:
    model.optimize() 


class Q1Model:
    """Solve Q1 with reference (R), individual (I) or community (C) metering."""

    def __init__(self, community: CommunityData, mode: str):
        self.community = community
        self.mode = mode
        if mode == "I":
            shares = community.contract.share
            total_share = sum(shares[member.consumer_id] for member in community.members)
            if total_share <= 0:
                raise ValueError("Individual cap shares must have a positive sum.")
            # Roundoff in the supplied shares must not change total feeder capacity.
            self.individual_caps_kW = {
                member.consumer_id: shares[member.consumer_id] / total_share
                * community.contract.capacity_limit_kW
                for member in community.members
            }

    def solve(self, env: gp.Env | None = None) -> Q1Result:
        if env is None:
            with gp.Env(params={"OutputFlag": 0}) as environment:
                return self.solve(env=environment)
        if self.mode == "C":
            return self._solve_community(env)
        schedules = {
            member.consumer_id: self._solve_member(member, env)
            for member in self.community.members
        }
        # Separate meters in R and I: add gross imports hour by hour.
        feeder_import = np.sum([s.grid_import_kW for s in schedules.values()], axis=0)
        feeder_export = np.sum([s.grid_export_kW for s in schedules.values()], axis=0)
        feeder_cap = self.community.contract.capacity_limit_kW
        return Q1Result(
            schedules, feeder_import, np.maximum(feeder_import - feeder_cap, 0), feeder_export
        )

    def _add_member(self, model: gp.Model, member: InputData) -> _MemberVariables:
        n_hours = member.n_hours
        hours = range(n_hours)
        name = member.consumer_id
        load = model.addVars(
            n_hours, lb=member.load_lower_kWh.tolist(), ub=member.load_upper_kWh.tolist(),
            name=f"{name}_load",
        )
        deviation = model.addVars(n_hours, obj=member.linear_disutility, name=f"{name}_deviation")
        model.addConstrs(
            (load[t] - float(member.reference_load[t]) <= deviation[t] for t in hours),
            name=f"{name}_deviation_up",
        )
        model.addConstrs(
            (float(member.reference_load[t]) - load[t] <= deviation[t] for t in hours),
            name=f"{name}_deviation_down",
        )
        model.addConstr(load.sum() >= member.min_daily_energy_kWh, name=f"{name}_daily_minimum")

        pv, charge, discharge, soc = {}, {}, {}, {}
        if np.any(member.pv_available > 0):
            pv = model.addVars(
                n_hours, ub=member.pv_available.tolist(), obj=member.pv_marginal_cost,
                name=f"{name}_pv",
            )
        if member.has_battery:
            charge = model.addVars(n_hours, ub=member.battery_max_charge_kW, name=f"{name}_charge")
            discharge = model.addVars(
                n_hours, ub=member.battery_max_discharge_kW, name=f"{name}_discharge"
            )
            soc = model.addVars(n_hours, ub=member.battery_capacity_kWh, name=f"{name}_soc")
            initial_soc = member.battery_initial_soc_kWh
            for t in hours:
                previous_soc = initial_soc if t == 0 else soc[t - 1]
                model.addConstr(
                    soc[t] == previous_soc + member.battery_charging_efficiency * charge[t]
                    - discharge[t] / member.battery_discharging_efficiency,
                    name=f"{name}_soc_balance[{t}]",
                )
            model.addConstr(soc[n_hours - 1] == initial_soc, name=f"{name}_terminal_soc")
        return _MemberVariables(load, deviation, pv, charge, discharge, soc)

    def _solve_member(self, member: InputData, env: gp.Env) -> MemberSchedule:
        contract = self.community.contract
        individual = self.mode == "I"
        discount = contract.tariff_discount_ratio if individual else 0.0
        cap = self.individual_caps_kW[member.consumer_id] if individual else None
        with gp.Model(f"{self.mode}_{member.consumer_id}", env=env) as model:
            variables = self._add_member(model, member)
            imports, exports = _add_meter(
                model, member.energy_price, member.import_tariff, member.export_tariff,
                discount, import_limit=member.max_import_kW, export_limit=member.max_export_kW,
                cap=cap, penalty_rate=contract.penalty_DKK_per_kWh,
            )
            model.addConstrs(
                (imports[t] - exports[t] == variables.net_demand(t) for t in range(member.n_hours)),
                name="energy_balance",
            )
            _optimize(model)
            metered = _meter_flows(imports, exports, member.n_hours)
            return self._member_schedule(member, variables, metered, model.ObjVal)

    def _member_schedule(
        self, member: InputData, variables: _MemberVariables,
        metered: tuple[np.ndarray, np.ndarray] | None = None, cost: float | None = None,
    ) -> MemberSchedule:
        n_hours = member.n_hours
        load = _values(variables.load, n_hours)
        pv = _values(variables.pv, n_hours)
        deviation = _values(variables.deviation, n_hours)
        charge = _values(variables.charge, n_hours)
        discharge = _values(variables.discharge, n_hours)
        if metered is None:
            net_import = load + charge - pv - discharge
            imports, exports = np.maximum(net_import, 0), np.maximum(-net_import, 0)
        else:
            imports, exports = metered
        if cost is None:
            cost = member.pv_marginal_cost * pv.sum() + member.linear_disutility * deviation.sum()

        penalized_import = 0.0
        if self.mode == "I":
            individual_cap = self.individual_caps_kW[member.consumer_id]
            penalized_import = float(np.maximum(imports - individual_cap, 0).sum())

        return MemberSchedule(
            grid_import_kW=imports,
            grid_export_kW=exports,
            load_kW=load,
            pv_kW=pv,
            deviation_kW=deviation,
            charge_kW=charge,
            discharge_kW=discharge,
            soc_kWh=_values(variables.soc, n_hours),
            cost_DKK=float(cost),
            penalized_import_kWh=penalized_import,
            penalty_DKK=self.community.contract.penalty_DKK_per_kWh * penalized_import,
        )

    def _solve_community(self, env: gp.Env) -> Q1Result:
        community = self.community
        contract = community.contract
        members = community.members
        n_hours = len(community.energy_price)
        with gp.Model("C_community", env=env) as model:
            variables = [self._add_member(model, member) for member in members]
            meter_import, meter_export = _add_meter(
                model, community.energy_price, community.import_tariff, community.export_tariff,
                contract.tariff_discount_ratio, export_limit=contract.export_capacity_limit_kW,
                cap=contract.capacity_limit_kW, penalty_rate=contract.penalty_DKK_per_kWh,
            )
            # An increase in the RHS adds demand, so Pi is the internal price.
            balance = model.addConstrs(
                (meter_import[t] - meter_export[t]
                 - gp.quicksum(v.net_demand(t) for v in variables) == 0
                 for t in range(n_hours)),
                name="community_balance",
            )
            _optimize(model)
            schedules = {
                member.consumer_id: self._member_schedule(member, member_variables)
                for member, member_variables in zip(members, variables)
            }
            imports, exports = _meter_flows(meter_import, meter_export, n_hours)
            prices = np.array([balance[t].Pi for t in range(n_hours)])
        tariff_factor = 1 - contract.tariff_discount_ratio
        import_price = community.energy_price + tariff_factor * community.import_tariff
        export_price = community.energy_price - tariff_factor * community.export_tariff
        exceedance = np.maximum(imports - contract.capacity_limit_kW, 0)
        return Q1Result(
            schedules, imports, exceedance, exports,
            shared_grid_cost_DKK=float(import_price @ imports - export_price @ exports),
            shared_penalty_DKK=float(contract.penalty_DKK_per_kWh * exceedance.sum()),
            balance_price_DKK_per_kWh=prices,
        )


def main():
    community = load_community("base", day="d1")
    with gp.Env(params={"OutputFlag": 0}) as env:
        cases = {mode: Q1Model(community, mode=mode).solve(env) for mode in ("R", "I", "C")}

    version = ".".join(map(str, gp.gurobi.version()))
    print(f"Q1 base case ({community.day}, {len(community.members)} consumers, Gurobi {version})")
    print(f"{'Metric':<37} {'R':>9} {'I':>9} {'C':>9}")
    summaries = [case.summary() for case in cases.values()]
    for metric in summaries[0]:
        digits = 0 if metric == "Hours above feeder cap" else 2
        values = " ".join(f"{summary[metric]:9.{digits}f}" for summary in summaries)
        print(f"{metric:<37} {values}")

    print("\nHour starting    Cap [kW]    R import [kW]    I import [kW]    C import [kW]")
    for hour, cap in enumerate(community.contract.capacity_limit_kW):
        imports = "".join(f"{case.feeder_import_kW[hour]:17.2f}" for case in cases.values())
        print(f"{hour:02d}:00            {cap:8.2f}{imports}")


if __name__ == "__main__":
    main()

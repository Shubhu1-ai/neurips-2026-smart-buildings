"""Baseline hybrid HVAC controller for NeurIPS 2026 Smart Buildings Competition."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from src.sysid import ThermalSysID


def _numeric_suffix(name: str) -> int:
    match = re.search(r"(\d+)$", name)
    return int(match.group(1)) if match else 0


class BaselinePIDController:
    """Fast, building-agnostic per-AHU/per-VAV PID + economizer + water-reset policy.

    Implements the exact competition interface:
        policy = BaselinePIDController(building_meta_data, action_spec)
        action = policy.get_action(obs)
    """

    SUPPLY_AIR_MIN_K = 285.0
    SUPPLY_AIR_MAX_K = 305.0
    MIN_STATIC_PRESSURE_PA = 200.0
    MAX_STATIC_PRESSURE_PA = 2000.0
    ECON_K_PER_PA = 0.00322

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any,
        kp: float = 0.5,
        ki: float = 0.02,
        kd: float = 0.1,
        integral_limit: float = 10.0,
        zone_damper_full_k: float = 2.0,
        reheat_full_k: float = 2.0,
        water_reset_full_k: float = 3.0,
    ):
        self.meta = building_meta_data
        self.action_spec = action_spec

        self.comfort_window = tuple(building_meta_data["comfort_temp_window"])
        self.eco_window = tuple(building_meta_data["eco_temp_window"])
        self.morning_start = int(building_meta_data["morning_start_hour"])
        self.evening_start = int(building_meta_data["evening_start_hour"])

        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])
        self.temp_indices = list(building_meta_data["temp_indices"])
        self.pressure_indices = list(building_meta_data["pressure_indices"])
        self.water_indices = list(building_meta_data["water_indices"])
        self.recirc_indices = list(building_meta_data["recirculation_indices"])
        self.zone_action_indices = building_meta_data["zone_action_indices"]
        self.field_names = list(building_meta_data["observation_field_names"])
        self.ahu_zone_assignments = building_meta_data["ahu_zone_assignments"]

        norm = building_meta_data["observation_normalization_metadata"]
        self.zone_temp_mean = float(norm["zone_air_temperature_sensor"]["sample_mean"])
        self.zone_temp_std = float(norm["zone_air_temperature_sensor"]["sample_std"])
        self.oa_temp_mean = float(norm["outside_air_temperature_sensor"]["sample_mean"])
        self.oa_temp_std = float(norm["outside_air_temperature_sensor"]["sample_std"])

        name_to_idx = {n: i for i, n in enumerate(self.field_names)}
        self.hod_sin_idx = name_to_idx["hod_sin_000"]
        self.hod_cos_idx = name_to_idx["hod_cos_000"]
        self.dow_sin_idx = name_to_idx["dow_sin_000"]
        self.dow_cos_idx = name_to_idx["dow_cos_000"]

        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit
        self.zone_damper_full_k = zone_damper_full_k
        self.reheat_full_k = reheat_full_k
        self.water_reset_full_k = water_reset_full_k

        self._build_mappings(name_to_idx)
        self.reset()

    def _build_mappings(self, name_to_idx: dict[str, int]) -> None:
        ahu_ids = sorted(self.ahu_zone_assignments.keys(), key=_numeric_suffix)
        self.n_ahu = min(len(self.temp_indices), len(ahu_ids))
        ahu_ids = ahu_ids[: self.n_ahu]

        self.ahus: list[dict[str, Any]] = []
        for i, ahu_id in enumerate(ahu_ids):
            zones = []
            for room in self.ahu_zone_assignments[ahu_id]:
                vav_id = room.replace("room_", "VAV_")
                t_idx = name_to_idx.get(f"{vav_id}_zone_air_temperature_sensor")
                if t_idx is None:
                    continue
                act = self.zone_action_indices.get(vav_id, {})
                zones.append(
                    {
                        "t_idx": t_idx,
                        "heat_sp_idx": name_to_idx.get(
                            f"{vav_id}_zone_air_heating_temperature_setpoint_sensor"
                        ),
                        "cool_sp_idx": name_to_idx.get(
                            f"{vav_id}_zone_air_cooling_temperature_setpoint_sensor"
                        ),
                        "damper_idx": act.get("supply_air_damper_percentage_command"),
                        "reheat_idx": act.get("reheat_valve_percentage_command"),
                    }
                )

            self.ahus.append(
                {
                    "temp_idx": self.temp_indices[i],
                    "pressure_idx": self.pressure_indices[i] if i < len(self.pressure_indices) else None,
                    "recirc_idx": self.recirc_indices[i] if i < len(self.recirc_indices) else None,
                    "oa_idx": name_to_idx.get(f"ahs_{ahu_id}_outside_air_temperature_sensor"),
                    "discrete_idx": i,
                    "zones": zones,
                }
            )

        self.water_temp_idx = self.water_indices[0] if self.water_indices else None
        self.water_pressure_idx = (
            self.pressure_indices[-1] if len(self.pressure_indices) > self.n_ahu else None
        )
        self.water_discrete_idx = self.n_discrete - 1

    def reset(self) -> None:
        self._integrals = np.zeros(self.n_ahu, dtype=np.float64)
        self._prev_errors = np.zeros(self.n_ahu, dtype=np.float64)

    def _schedule_band(self, obs: np.ndarray) -> tuple[float, float]:
        hour_rad = np.arctan2(obs[self.hod_sin_idx], obs[self.hod_cos_idx])
        hour = (hour_rad / (2.0 * np.pi) * 24.0) % 24.0
        dow_rad = np.arctan2(obs[self.dow_sin_idx], obs[self.dow_cos_idx])
        dow = int(round((dow_rad / (2.0 * np.pi) * 7.0) % 7.0)) % 7
        is_workday = dow < 5
        if is_workday and (self.morning_start <= hour < self.evening_start):
            return self.comfort_window
        return self.eco_window

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)

        sched_lo, sched_hi = self._schedule_band(obs)
        any_heating = False
        any_active = False
        max_heat_deficit = 0.0

        for i, ahu in enumerate(self.ahus):
            zones = ahu["zones"]
            if not zones:
                continue

            # Compute per-zone temperatures and deviations from band.
            zone_temps = []
            zone_bands = []
            worst_err = 0.0  # positive => too cold (needs heat), negative => too hot (needs cool)
            needs_heat = False
            needs_cool = False

            for z in zones:
                tz = float(obs[z["t_idx"]]) * self.zone_temp_std + self.zone_temp_mean
                lo = float(obs[z["heat_sp_idx"]]) if z["heat_sp_idx"] is not None else sched_lo
                hi = float(obs[z["cool_sp_idx"]]) if z["cool_sp_idx"] is not None else sched_hi
                if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
                    lo, hi = sched_lo, sched_hi

                zone_temps.append(tz)
                zone_bands.append((lo, hi))

                if tz < lo:
                    err = lo - tz
                    needs_heat = True
                    max_heat_deficit = max(max_heat_deficit, err)
                    if abs(err) > abs(worst_err):
                        worst_err = err
                elif tz > hi:
                    err = hi - tz  # negative
                    needs_cool = True
                    if abs(err) > abs(worst_err):
                        worst_err = err

            if needs_heat or needs_cool:
                discrete[ahu["discrete_idx"]] = 1
                any_active = True
                if needs_heat:
                    any_heating = True

                self._integrals[i] = np.clip(
                    self._integrals[i] + worst_err, -self.integral_limit, self.integral_limit
                )
                deriv = worst_err - self._prev_errors[i]
                self._prev_errors[i] = worst_err
                u = float(np.clip(self.kp * worst_err + self.ki * self._integrals[i] + self.kd * deriv, -1.0, 1.0))
            else:
                self._prev_errors[i] = 0.0
                self._integrals[i] *= 0.9
                u = 0.0

            continuous[ahu["temp_idx"]] = u
            effort = abs(u)
            if ahu["pressure_idx"] is not None:
                continuous[ahu["pressure_idx"]] = 2.0 * effort - 1.0 if discrete[ahu["discrete_idx"]] else -1.0

            # Economizer recirculation modulation
            if ahu["recirc_idx"] is not None:
                if discrete[ahu["discrete_idx"]] and ahu["oa_idx"] is not None and zone_temps:
                    t_oa = float(obs[ahu["oa_idx"]]) * self.oa_temp_std + self.oa_temp_mean
                    t_ret = float(np.mean(zone_temps))
                    p_est = self.MIN_STATIC_PRESSURE_PA + effort * (
                        self.MAX_STATIC_PRESSURE_PA - self.MIN_STATIC_PRESSURE_PA
                    )
                    if needs_cool and not needs_heat and (t_ret - t_oa) > self.ECON_K_PER_PA * p_est:
                        t_sup_target = 0.5 * (self.SUPPLY_AIR_MIN_K + self.SUPPLY_AIR_MAX_K) + u * 0.5 * (
                            self.SUPPLY_AIR_MAX_K - self.SUPPLY_AIR_MIN_K
                        )
                        denom = t_ret - t_oa
                        if denom > 0.5:
                            r_frac = np.clip((t_sup_target - t_oa) / denom, 0.0, 1.0)
                        else:
                            r_frac = 0.0
                        continuous[ahu["recirc_idx"]] = 2.0 * r_frac - 1.0
                    else:
                        continuous[ahu["recirc_idx"]] = 1.0  # max recirculation
                else:
                    continuous[ahu["recirc_idx"]] = 1.0

            # Per-VAV damper and reheat valve
            for z, tz, (lo, hi) in zip(zones, zone_temps, zone_bands):
                if z["damper_idx"] is not None:
                    if tz < lo:
                        excursion = lo - tz
                    elif tz > hi:
                        excursion = tz - hi
                    else:
                        excursion = 0.0
                    damper_frac = min(1.0, excursion / self.zone_damper_full_k)
                    continuous[z["damper_idx"]] = 2.0 * damper_frac - 1.0
                if z["reheat_idx"] is not None:
                    if tz < lo:
                        heat_frac = min(1.0, (lo - tz) / self.reheat_full_k)
                        continuous[z["reheat_idx"]] = 2.0 * heat_frac - 1.0
                    else:
                        continuous[z["reheat_idx"]] = -1.0

        # Hot-water system
        if any_heating:
            discrete[self.water_discrete_idx] = 1
            water_frac = min(1.0, max_heat_deficit / self.water_reset_full_k)
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = 2.0 * water_frac - 1.0
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = 1.0
        elif any_active:
            discrete[self.water_discrete_idx] = 0
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = -1.0
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = -1.0

        continuous = np.nan_to_num(continuous, nan=0.0, posinf=1.0, neginf=-1.0)
        continuous = np.clip(continuous, -1.0, 1.0).astype(np.float32)
        discrete = np.clip(discrete, 0, 1).astype(np.int32)
        return {"continuous_action": continuous, "discrete_action": discrete}


class AdaptiveMPCPolicy(BaselinePIDController):
    """PID controller with conservative six-step thermal preconditioning.

    The online model is observational until it has enough transitions.  It then
    tightens the upcoming unoccupied band only if free-float temperatures
    predict an actual comfort-window violation, avoiding the previous policy's
    unconditional cost spike whenever ``comfort_mode_soon`` was set.
    """

    MIN_MODEL_UPDATES = 24
    PRECONDITION_MARGIN_K = 0.25

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any):
        super().__init__(building_meta_data, action_spec)
        name_to_idx = {n: i for i, n in enumerate(self.field_names)}
        self.comfort_soon_idx = name_to_idx.get("comfort_mode_soon")
        self._flat_zones = [z for ahu in self.ahus for z in ahu["zones"]]
        self.sysid = ThermalSysID(num_zones=max(1, len(self._flat_zones)))
        self._last_u = np.zeros(max(1, len(self._flat_zones)), dtype=np.float64)

    def reset(self) -> None:
        super().reset()
        # BaselinePIDController.__init__ invokes reset before this subclass
        # creates its online-model state.
        if hasattr(self, "sysid"):
            self.sysid.reset()
        if hasattr(self, "_last_u"):
            self._last_u.fill(0.0)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        pred_temps = np.empty(0, dtype=np.float64)
        if self._flat_zones:
            z_temps = np.array(
                [float(obs[z["t_idx"]]) * self.zone_temp_std + self.zone_temp_mean for z in self._flat_zones],
                dtype=np.float64,
            )
            oa_vals = [
                float(obs[ahu["oa_idx"]]) * self.oa_temp_std + self.oa_temp_mean
                for ahu in self.ahus
                if ahu["oa_idx"] is not None
            ]
            t_oa = float(np.mean(oa_vals)) if oa_vals else 293.0
            self.sysid.update(z_temps, t_oa, self._last_u)
            if self.sysid.updates >= self.MIN_MODEL_UPDATES:
                pred_temps = self.sysid.predict_free_float(z_temps, t_oa, horizon=6)

        comfort_soon = self.comfort_soon_idx is not None and float(obs[self.comfort_soon_idx]) > 0.5
        low, high = self.comfort_window
        predicted_violation = pred_temps.size and (
            np.any(pred_temps < low - self.PRECONDITION_MARGIN_K)
            or np.any(pred_temps > high + self.PRECONDITION_MARGIN_K)
        )
        original_eco = self.eco_window
        if comfort_soon and predicted_violation:
            self.eco_window = self.comfort_window
        try:
            action = super().get_action(obs)
        finally:
            self.eco_window = original_eco

        if self._flat_zones:
            cont = action["continuous_action"]
            for idx, z in enumerate(self._flat_zones):
                reheat = 0.5 * (float(cont[z["reheat_idx"]]) + 1.0) if z["reheat_idx"] is not None else 0.0
                damper = 0.5 * (float(cont[z["damper_idx"]]) + 1.0) if z["damper_idx"] is not None else 0.0
                self._last_u[idx] = reheat - 0.5 * damper
        return action

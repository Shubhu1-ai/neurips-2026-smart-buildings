"""Control policies for the NeurIPS 2026 Smart Buildings competition.

All policies share one structure: per-zone VAV loops under a per-AHU loop, with
the AHU loop driven by the *worst* zone it serves. Comfort is charged linearly
from the first fraction of a kelvin outside the band and quadratically past
5 K, summed over zones, so the worst zone is what actually costs money.

Key facts this file relies on (see the starter-kit transfer_policy docstring):

* The continuous action is interleaved. Read the index lists from the metadata.
* Zero is the middle of each range, not off. Write every slot you care about.
* The AHU can only cool: supply air = min(mixed air, setpoint). All heat comes
  from the VAV reheat coils, fed by the hot-water loop.
* The comfort band in the reward is the zone's own heating/cooling setpoint
  sensors, so reading those sensors makes controller and scorer agree.
* Unoccupied zones cost nothing in the reward: `normalized_productivity_regret`
  is weighted by zone occupancy. So idling an unoccupied building is free.
"""

from __future__ import annotations

from typing import Any

import numpy as np

SUPPLY_AIR_MIN_K = 285.0
SUPPLY_AIR_MAX_K = 305.0
MIN_STATIC_PRESSURE_PA = 200.0
STATIC_PRESSURE_MAX_PA = 2000.0
ECON_K_PER_PA = 0.00322


class _ZoneTable:
    """Index tables built once per building."""

    def __init__(self, meta: dict[str, Any]) -> None:
        self.names = list(meta["observation_field_names"])
        self.index = {name: i for i, name in enumerate(self.names)}
        self.n_cont = int(meta["n_continuous_action"])
        self.n_disc = int(meta["n_discrete_action"])

        self.temp_act = list(meta["temp_indices"])
        self.press_act = list(meta["pressure_indices"])
        self.water_act = list(meta["water_indices"])
        self.recirc_act = list(meta["recirculation_indices"])
        self.zone_act = meta["zone_action_indices"]

        norm = meta["observation_normalization_metadata"]["zone_air_temperature_sensor"]
        self.t_mean = float(norm["sample_mean"])
        self.t_std = float(norm["sample_std"])

        self.now_idx = self.index.get("comfort_mode_now")
        self.soon_idx = self.index.get("comfort_mode_soon")

        # Hour of day and day of week, cyclically encoded.
        self.hod = (
            self.index.get("hod_sin_000"),
            self.index.get("hod_cos_000"),
        )
        self.dow = (
            self.index.get("dow_sin_000"),
            self.index.get("dow_cos_000"),
        )

        self.comfort_window = tuple(meta["comfort_temp_window"])
        self.eco_window = tuple(meta["eco_temp_window"])
        self.morning_start_hour = float(meta["morning_start_hour"])
        self.evening_start_hour = float(meta["evening_start_hour"])

        # AHUs in index order, with the zones they serve.
        assignments = meta["ahu_zone_assignments"]
        ahu_ids = sorted(assignments, key=_suffix)
        self.n_ahu = min(len(self.temp_act), len(ahu_ids))
        self.ahus: list[dict[str, Any]] = []
        for i in range(self.n_ahu):
            ahu_id = ahu_ids[i]
            zones = []
            for room in assignments[ahu_id]:
                vav = room.replace("room_", "VAV_")
                t_i = self.index.get(f"{vav}_zone_air_temperature_sensor")
                if t_i is None:
                    continue
                acts = self.zone_act.get(vav, {})
                zones.append(
                    {
                        "vav": vav,
                        "t_idx": t_i,
                        "heat_sp": self.index.get(
                            f"{vav}_zone_air_heating_temperature_setpoint_sensor"
                        ),
                        "cool_sp": self.index.get(
                            f"{vav}_zone_air_cooling_temperature_setpoint_sensor"
                        ),
                        "damper": acts.get("supply_air_damper_percentage_command"),
                        "reheat": acts.get("reheat_valve_percentage_command"),
                        "airflow_sp": self.index.get(f"{vav}_air_flow_rate_setpoint"),
                    }
                )
            self.ahus.append(
                {
                    "id": ahu_id,
                    "temp": self.temp_act[i],
                    "press": self.press_act[i] if i < len(self.press_act) else None,
                    "recirc": (
                        self.recirc_act[i] if i < len(self.recirc_act) else None
                    ),
                    "run": i,
                    "oat": self.index.get(f"ahs_{ahu_id}_outside_air_temperature_sensor"),
                    "zones": zones,
                }
            )

        self.water_temp = self.water_act[0] if self.water_act else None
        self.water_press = (
            self.press_act[-1] if len(self.press_act) > self.n_ahu else None
        )
        self.pump_run = self.n_disc - 1

    def temp_k(self, obs: np.ndarray, i: int) -> float:
        return float(obs[i]) * self.t_std + self.t_mean


def _suffix(name: str) -> int:
    digits = "".join(ch for ch in name if ch.isdigit())
    return int(digits) if digits else 0


def _deadband(temp: float, lo: float, hi: float) -> float:
    if temp < lo:
        return lo - temp
    if temp > hi:
        return hi - temp
    return 0.0


class BalancePolicy:
    """Schedule-aware, sensor-band, worst-zone controller.

    Modes:
      * occupied (or comfort mode now): hold every zone inside its own setpoint
        band from the zone sensors.
      * shortly before occupancy (comfort mode soon): pre-heat toward the
        comfort band, because the fabric lags the plant.
      * otherwise: idle. An unoccupied zone carries no comfort charge, so any
        conditioning now is pure cost.
    """

    name = "balance"
    PREHEAT = True
    USE_SENSOR_BAND = True
    IDLE_WHEN_EMPTY = True
    # Night setback in kelvin below/above the comfort band. Zero means "let the
    # building float when empty", which is cheapest but forces a long recovery
    # at the start of the occupied day, and every one of those steps is charged
    # at full occupancy. A small floor buys that back for little gas.
    NIGHT_DROP = 1.0
    KP = 0.6
    KI = 0.02
    KD = 0.05
    INTEGRAL_LIMIT = 8.0
    HYST_K = 0.15
    DAMPER_FULL_K = 1.5
    REHEAT_FULL_K = 2.0
    ECONOMIZER = True

    def __init__(self, meta: dict[str, Any], action_spec: Any) -> None:
        self.meta = meta
        self.t = _ZoneTable(meta)
        self.integral = [0.0] * self.t.n_ahu
        self.prev_err = [0.0] * self.t.n_ahu

    # -- helpers ---------------------------------------------------------
    def _band(self, obs, zone, default_band):
        if not self.USE_SENSOR_BAND:
            return default_band
        lo = hi = None
        if zone["heat_sp"] is not None:
            lo = float(obs[zone["heat_sp"]])
        if zone["cool_sp"] is not None:
            hi = float(obs[zone["cool_sp"]])
        if lo is None or hi is None:
            return default_band
        if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
            return default_band
        return lo, hi

    def _clock(self, obs):
        hour = day = None
        if self.t.hod[0] is not None:
            ang = np.arctan2(obs[self.t.hod[0]], obs[self.t.hod[1]])
            hour = (ang % (2 * np.pi)) / (2 * np.pi) * 24.0
        if self.t.dow[0] is not None:
            ang = np.arctan2(obs[self.t.dow[0]], obs[self.t.dow[1]])
            day = (ang % (2 * np.pi)) / (2 * np.pi) * 7.0
        return hour, day

    def _mode(self, obs) -> str:
        now = self.t.now_idx is not None and float(obs[self.t.now_idx]) > 0.5
        soon = self.t.soon_idx is not None and float(obs[self.t.soon_idx]) > 0.5
        if now:
            return "now"
        if soon and self.PREHEAT:
            return "pre"
        if self.t.now_idx is None:
            # No schedule flags exposed: fall back to the clock.
            hour, day = self._clock(obs)
            if hour is not None and day is not None:
                if day < 5 and self.t.morning_start_hour <= hour < self.t.evening_start_hour:
                    return "now"
        return "off"

    def _targets(self, obs, mode):
        """(low, high, read_zone_sensors) for this step."""
        lo, hi = self.t.comfort_window
        if mode == "pre":
            return lo, hi, False
        if mode == "off":
            return lo - self.NIGHT_DROP, hi + self.NIGHT_DROP, False
        return lo, hi, self.USE_SENSOR_BAND

    # -- main ------------------------------------------------------------
    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        t = self.t
        cont = np.zeros(t.n_cont, dtype=np.float32)
        disc = np.zeros(t.n_disc, dtype=np.int32)
        mode = self._mode(obs)

        # Failsafe defaults: dampers shut to the ventilation floor, reheat off,
        # fan at its minimum, hot water off. Every slot written.
        for ahu in t.ahus:
            for z in ahu["zones"]:
                if z["damper"] is not None:
                    cont[z["damper"]] = -1.0
                if z["reheat"] is not None:
                    cont[z["reheat"]] = -1.0
            cont[ahu["temp"]] = 1.0  # do not cool when idle
            if ahu["press"] is not None:
                cont[ahu["press"]] = -1.0
            if ahu["recirc"] is not None:
                cont[ahu["recirc"]] = 1.0
        if t.water_temp is not None:
            cont[t.water_temp] = -1.0
        if t.water_press is not None:
            cont[t.water_press] = -1.0

        if mode == "off" and self.IDLE_WHEN_EMPTY and self.NIGHT_DROP <= 0.0:
            return {"continuous_action": cont, "discrete_action": disc}

        band_lo, band_hi, use_sensor = self._targets(obs, mode)

        any_heat = False
        any_active = False

        for i, ahu in enumerate(t.ahus):
            if not ahu["zones"]:
                continue
            worst = 0.0
            for z in ahu["zones"]:
                lo, hi = (
                    self._band(obs, z, (band_lo, band_hi))
                    if use_sensor
                    else (band_lo, band_hi)
                )
                lo += self.HYST_K
                hi -= self.HYST_K
                if hi <= lo:
                    lo, hi = band_lo, band_hi
                err = _deadband(t.temp_k(obs, z["t_idx"]), lo, hi)
                if abs(err) > abs(worst):
                    worst = err

                damper = float(np.clip(abs(err) / self.DAMPER_FULL_K, 0.0, 1.0))
                if z["damper"] is not None:
                    cont[z["damper"]] = 2.0 * damper - 1.0
                if z["reheat"] is not None:
                    heat = float(np.clip(err / self.REHEAT_FULL_K, 0.0, 1.0))
                    cont[z["reheat"]] = 2.0 * heat - 1.0
                if err > 0:
                    any_heat = True

            if worst == 0.0:
                self.integral[i] *= 0.5
                self.prev_err[i] = 0.0
                continue

            self.integral[i] = float(
                np.clip(self.integral[i] + worst, -self.INTEGRAL_LIMIT, self.INTEGRAL_LIMIT)
            )
            deriv = worst - self.prev_err[i]
            self.prev_err[i] = worst
            u = self.KP * worst + self.KI * self.integral[i] + self.KD * deriv
            u = float(np.clip(u, -1.0, 1.0))

            if u > 0:  # too cold: keep the AHU from cooling, heat with reheat
                cont[ahu["temp"]] = 1.0
            else:  # too hot: cool the supply air
                cont[ahu["temp"]] = u
            if ahu["press"] is not None:
                cont[ahu["press"]] = float(np.clip(2.0 * abs(u) - 1.0, -1.0, 1.0))
            if ahu["recirc"] is not None:
                cont[ahu["recirc"]] = (
                    self._recirc(obs, ahu, u, band_lo, band_hi)
                    if self.ECONOMIZER
                    else 1.0
                )
            disc[ahu["run"]] = 1
            any_active = True

        if t.water_temp is not None:
            cont[t.water_temp] = 1.0 if any_heat else -1.0
        if t.water_press is not None:
            cont[t.water_press] = 1.0 if any_heat else -1.0
        if 0 <= t.pump_run < t.n_disc:
            disc[t.pump_run] = 1 if any_active else 0

        return {"continuous_action": cont, "discrete_action": disc}

    def _recirc(self, obs, ahu, u, lo, hi) -> float:
        """Proportional economizer: mix to the supply-air target, if it pays."""
        if u >= 0.0 or ahu["oat"] is None:
            return 1.0
        outside = float(obs[ahu["oat"]])
        inside = float(
            np.mean([self.t.temp_k(obs, z["t_idx"]) for z in ahu["zones"]])
        )
        if not np.isfinite(outside) or outside >= inside:
            return 1.0
        press = float(np.clip(2.0 * abs(u) - 1.0, -1.0, 1.0))
        pressure_pa = max((press + 1.0) * 0.5 * STATIC_PRESSURE_MAX_PA, MIN_STATIC_PRESSURE_PA)
        if (inside - outside) <= pressure_pa * ECON_K_PER_PA:
            return 1.0
        target = SUPPLY_AIR_MIN_K + (u + 1.0) * 0.5 * (
            SUPPLY_AIR_MAX_K - SUPPLY_AIR_MIN_K
        )
        target = max(target, lo)
        if inside <= target:
            return 1.0
        frac = (inside - target) / (inside - outside)
        return float(2.0 * float(np.clip(1.0 - frac, 0.0, 1.0)) - 1.0)


class SmartPolicy(BalancePolicy):
    """Timed recovery: start conditioning only as early as the plant needs.

    Holding the comfort band around the clock wastes gas every night. Floating
    all night is cheap but pays full-occupancy comfort regret through the whole
    morning recovery. The middle way is to measure how fast the building
    actually moves, then start `deficit / rate` hours before occupancy, and to
    stop at the band edge instead of overshooting.
    """

    name = "smart"
    NIGHT_DROP = 0.0
    NIGHT_CEIL = 2.0
    MIN_LEAD_H = 0.25
    MAX_LEAD_H = 4.0
    DEFAULT_LEAD_H = 1.0
    RATE_MIN_K_H = 0.05
    APPROACH_K = 0.15

    def __init__(self, meta: dict[str, Any], action_spec: Any) -> None:
        super().__init__(meta, action_spec)
        self._hist: list[float] = []
        self._rate_heat = 0.0  # K/h, measured while heating
        self._rate_cool = 0.0  # K/h, measured while cooling
        self._hist_len = 24  # 2 hours of 5-minute steps

    def _temps(self, obs) -> list[float]:
        out = []
        for ahu in self.t.ahus:
            for z in ahu["zones"]:
                out.append(self.t.temp_k(obs, z["t_idx"]))
        return out

    def _lead_hours(self, obs) -> float:
        temps = self._temps(obs)
        if not temps:
            return 0.0
        lo, hi = self.t.comfort_window
        heat_deficit = lo + self.APPROACH_K - min(temps)
        cool_deficit = max(temps) - (hi - self.APPROACH_K)
        if heat_deficit > 0 and heat_deficit >= cool_deficit:
            rate = max(self._rate_heat, self.RATE_MIN_K_H)
            lead = heat_deficit / rate
        elif cool_deficit > 0:
            rate = max(self._rate_cool, self.RATE_MIN_K_H)
            lead = cool_deficit / rate
        else:
            return 0.0
        return float(np.clip(lead, self.MIN_LEAD_H, self.MAX_LEAD_H))

    def _update_rate(self, obs, mode) -> None:
        temps = self._temps(obs)
        if not temps:
            return
        mid = 0.5 * (min(temps) + max(temps))
        self._hist.append(mid)
        if len(self._hist) > self._hist_len:
            self._hist.pop(0)
        if len(self._hist) < self._hist_len:
            return
        hours = (self._hist_len - 1) * 5.0 / 60.0
        delta = self._hist[-1] - self._hist[0]
        rate = delta / hours
        if mode in ("now", "pre"):
            if rate > 0:
                self._rate_heat = 0.7 * self._rate_heat + 0.3 * rate
            else:
                self._rate_cool = 0.7 * self._rate_cool + 0.3 * -rate

    def _mode(self, obs) -> str:
        if self.t.now_idx is not None and float(obs[self.t.now_idx]) > 0.5:
            return "now"
        self._update_rate(obs, "idle")
        hour, day = self._clock(obs)
        if hour is not None and day is not None and day < 5.0:
            to_start = (self.t.morning_start_hour - hour) % 24.0
            if 0.0 < to_start <= self._lead_hours(obs):
                return "pre"
        if self.t.soon_idx is not None and float(obs[self.t.soon_idx]) > 0.5:
            return "pre"
        return "off"

    def _targets(self, obs, mode):
        lo, hi = self.t.comfort_window
        if mode == "pre":
            return lo + self.APPROACH_K, hi - self.APPROACH_K, False
        if mode == "off":
            return lo - self.NIGHT_DROP, hi + self.NIGHT_CEIL, False
        return lo + self.APPROACH_K, hi - self.APPROACH_K, False


class NoPreheatPolicy(BalancePolicy):
    """Ablation: no pre-heat, condition only while the schedule says occupied."""

    name = "nopreheat"
    PREHEAT = False


class FloatPolicy(BalancePolicy):
    """Ablation: let the building float when empty (no night floor)."""

    name = "float"
    NIGHT_DROP = 0.0
    PREHEAT = False


class NightTwoPolicy(BalancePolicy):
    """Ablation: a wider 2 K night floor."""

    name = "night2"
    NIGHT_DROP = 2.0


class NoEconomizerPolicy(BalancePolicy):
    """Ablation: hold recirculation at the ventilation cap."""

    name = "noecon"
    ECONOMIZER = False


class AlwaysOnPolicy(BalancePolicy):
    """Ablation: no unoccupied idle, follow the sensor band at all hours."""

    name = "alwayson"
    IDLE_WHEN_EMPTY = False


POLICY_REGISTRY = {
    cls.name: cls
    for cls in (
        BalancePolicy,
        NoPreheatPolicy,
        NoEconomizerPolicy,
        AlwaysOnPolicy,
        FloatPolicy,
        NightTwoPolicy,
        SmartPolicy,
    )
}

# Reference policies from the starter kit, so a run can measure mine against
# them on the same scenarios and step count.
try:  # pragma: no cover - optional, only for comparison runs
    from smart_buildings.baselines.bang_bang import BangBangPolicy
    from smart_buildings.baselines.fixed_setpoint import FixedSetpointPolicy
    from smart_buildings.baselines.pid import PIDPolicy
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy

    POLICY_REGISTRY.update(
        {
            "bang_bang": BangBangPolicy,
            "fixed_setpoint": FixedSetpointPolicy,
            "pid": PIDPolicy,
            "pid_water": PIDWaterResetPolicy,
        }
    )
except ImportError:  # pragma: no cover
    pass

# The owner's model-inversion policy, extracted verbatim from his notebook.
try:  # pragma: no cover
    from mi_policy import ModelInversionPolicy

    POLICY_REGISTRY["mi"] = ModelInversionPolicy

    from mi_variants import VARIANTS as MI_VARIANTS

    POLICY_REGISTRY.update(MI_VARIANTS)
except Exception:  # noqa: BLE001 - optional module
    pass

# Controller v2: model inversion with a per-zone learned band inset.
try:  # pragma: no cover
    from mv2_policy import (
        AdaptiveBandPolicy,
        DeeperRecoveryPolicy,
        EarlyRecoveryPolicy,
    )

    POLICY_REGISTRY[AdaptiveBandPolicy.name] = AdaptiveBandPolicy
    POLICY_REGISTRY[EarlyRecoveryPolicy.name] = EarlyRecoveryPolicy
    POLICY_REGISTRY[DeeperRecoveryPolicy.name] = DeeperRecoveryPolicy
except Exception:  # noqa: BLE001 - optional module
    pass

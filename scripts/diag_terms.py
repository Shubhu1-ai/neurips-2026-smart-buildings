"""Split one scenario's score into blower, chiller, pump and gas, per hour.

Reads the RewardInfo proto the environment already builds every step (by
wrapping ``get_reward_info_and_response``), so nothing is recomputed and the
run is bit-identical to a plain evaluation. Writes a JSON summary.

Usage:
    python scripts/diag_terms.py <scenarios-dir> <building> <weather> <policy> \
        <steps> <out.json>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "starter-kit"
# Resolve argv paths before the chdir: every scenario path is relative to the
# repo root, and the kit chdir would apply that prefix twice.
_SCEN_BASE = Path(sys.argv[1]).resolve()
_OUT_PATH = Path(sys.argv[6]).resolve()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(KIT))
os.chdir(KIT)

from smart_buildings.smart_control.utils import conversion_utils  # noqa: E402
from smart_buildings.smart_control.utils.scenario_generator import (  # noqa: E402
    SimulationTracker,
)
from run_eval import create_meta, load_env  # noqa: E402
import policies  # noqa: E402


def main() -> int:
    scen_dir = _SCEN_BASE / sys.argv[2] / sys.argv[3]
    policy_key = sys.argv[4]
    steps = int(sys.argv[5])
    out_path = _OUT_PATH

    env = load_env(scen_dir / "config.gin")
    rf = env.reward_function
    rec: dict[str, list] = {
        k: []
        for k in ("hour", "occ", "blower", "ac", "pump", "gas",
                  "e_cost_blower", "e_cost_ac", "e_cost_pump", "g_cost",
                  "c_elec", "c_gas", "d_energy", "d_carbon", "shortfall")
    }

    original = env.get_reward_info_and_response
    seen: set = set()

    def wrapped():
        info, resp = original()
        t0 = conversion_utils.proto_to_pandas_timestamp(info.start_timestamp)
        t1 = conversion_utils.proto_to_pandas_timestamp(info.end_timestamp)
        # The environment asks for this reward more than once per step, so
        # record each simulator step once or every total doubles.
        if t0 in seen:
            return info, resp
        seen.add(t0)
        blower = ac = pump = gas = 0.0
        for a in info.air_handler_reward_infos.values():
            blower += abs(a.blower_electrical_energy_rate)
            ac += abs(a.air_conditioning_electrical_energy_rate)
        for b in info.boiler_reward_infos.values():
            gas += max(b.natural_gas_heating_energy_rate, 0.0)
            pump += abs(b.pump_electrical_energy_rate)
        for h in info.heat_pump_reward_infos.values():
            gas += max(h.electricity_heating_energy_rate, 0.0)
            pump += abs(h.pump_electrical_energy_rate)

        ec = rf._electricity_energy_cost
        gc = rf._natural_gas_energy_cost
        cb = ec.cost(t0, t1, blower)
        ca = ec.cost(t0, t1, ac)
        cp = ec.cost(t0, t1, pump)
        cg = gc.cost(t0, t1, gas)
        d_energy = ec.cost(t0, t1, rf._max_electricity_rate) + gc.cost(
            t0, t1, rf._max_natural_gas_rate
        )
        d_carbon = ec.carbon(t0, t1, rf._max_electricity_rate) + gc.carbon(
            t0, t1, rf._max_natural_gas_rate
        )

        shortfall = 0.0
        occ = 0.0
        for z in info.zone_reward_infos.values():
            o = z.average_occupancy
            if o <= 0:
                continue
            occ += o
            lo = z.heating_setpoint_temperature
            hi = z.cooling_setpoint_temperature
            t = z.zone_air_temperature
            dev = max(lo - t, 0.0) + max(t - hi, 0.0)
            shortfall += o * dev

        rec["hour"].append(t0.hour + t0.minute / 60.0)
        rec["occ"].append(occ)
        rec["blower"].append(blower)
        rec["ac"].append(ac)
        rec["pump"].append(pump)
        rec["gas"].append(gas)
        rec["e_cost_blower"].append(cb)
        rec["e_cost_ac"].append(ca)
        rec["e_cost_pump"].append(cp)
        rec["g_cost"].append(cg)
        rec["c_elec"].append(ec.carbon(t0, t1, blower + ac + pump))
        rec["c_gas"].append(gc.carbon(t0, t1, gas))
        rec["d_energy"].append(d_energy)
        rec["d_carbon"].append(d_carbon)
        rec["shortfall"].append(shortfall)
        return info, resp

    env.get_reward_info_and_response = wrapped

    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    tracker.reset()
    meta = create_meta(env, scen_dir)
    pol = policies.POLICY_REGISTRY[policy_key](meta, env.action_spec())

    rewards = []
    obs = tracker.last_obs
    for _ in range(steps):
        act = pol.get_action(obs)
        obs, r, term, trunc, _ = tracker.step(
            {
                "continuous_action": np.asarray(act["continuous_action"], dtype=np.float32),
                "discrete_action": np.asarray(act["discrete_action"], dtype=np.int32),
            }
        )
        rewards.append(r)
        if len(rewards) % 288 == 0:
            print(f"  step {len(rewards)} r={r:+.5f}", flush=True)
        if term or trunc:
            break

    n = len(rewards)
    arr = {k: np.asarray(v, dtype=float) for k, v in rec.items() if v}
    name = f"{sys.argv[2]}/{sys.argv[3]}"
    hours = arr["hour"]

    comp = {}
    for label, wcol, ecol in (
        ("blower", "blower", "e_cost_blower"),
        ("chiller", "ac", "e_cost_ac"),
        ("pump", "pump", "e_cost_pump"),
        ("gas", "gas", "g_cost"),
    ):
        comp[label] = {
            "mean_W": float(arr[wcol].mean()),
            "sum_$": float(arr[ecol].sum()),
            "energy_term": float((arr[ecol] / arr["d_energy"]).sum()),
        }
    carbon_term = {
        "electric": float((arr["c_elec"] / arr["d_carbon"]).sum()),
        "gas": float((arr["c_gas"] / arr["d_carbon"]).sum()),
    }

    hourly = {}
    for h in range(24):
        m = (hours >= h) & (hours < h + 1)
        if not m.any():
            continue
        hourly[h] = {
            "steps": int(m.sum()),
            "occ_steps": float((arr["occ"][m] > 0).mean()),
            "gas_W": float(arr["gas"][m].mean()),
            "chiller_W": float(arr["ac"][m].mean()),
            "blower_W": float(arr["blower"][m].mean()),
            "shortfall_per_occ": float(
                arr["shortfall"][m].sum() / max(arr["occ"][m].sum(), 1e-9)
            ),
            "energy_term_per_step": float((arr["e_cost_blower"][m] / arr["d_energy"][m]).mean()
                                         + (arr["e_cost_ac"][m] / arr["d_energy"][m]).mean()
                                         + (arr["e_cost_pump"][m] / arr["d_energy"][m]).mean()
                                         + (arr["g_cost"][m] / arr["d_energy"][m]).mean()),
            "carbon_term_per_step": float((arr["c_elec"][m] / arr["d_carbon"][m]).mean()
                                          + (arr["c_gas"][m] / arr["d_carbon"][m]).mean()),
        }

    # Per-day split: the metric ends 30 days after the simulator starts, so the
    # first day carries the cost of a model that has not seen this building.
    day_idx = (np.arange(n) // 288).astype(int)
    daily = {}
    for d in np.unique(day_idx):
        m = day_idx == d
        daily[int(d) + 1] = {
            "steps": int(m.sum()),
            "score": float(-np.mean(np.asarray(rewards)[m])),
            "gas_W": float(arr["gas"][m].mean()),
            "chiller_W": float(arr["ac"][m].mean()),
            "blower_W": float(arr["blower"][m].mean()),
            "comfort_term": float(
                -0.6 * np.mean(
                    np.asarray(
                        [c["normalized_productivity_regret"]
                         for c in tracker.reward_components]
                    )[m]
                )
            ),
            "energy_term": float((arr["g_cost"][m] / arr["d_energy"][m]).sum()
                                 + (arr["e_cost_blower"][m] / arr["d_energy"][m]).sum()
                                 + (arr["e_cost_ac"][m] / arr["d_energy"][m]).sum()
                                 + (arr["e_cost_pump"][m] / arr["d_energy"][m]).sum()),
            "carbon_term": float((arr["c_elec"][m] / arr["d_carbon"][m]).sum()
                                 + (arr["c_gas"][m] / arr["d_carbon"][m]).sum()),
        }

    total = -float(np.sum(rewards)) / n
    out = {
        "scenario": name,
        "policy": policy_key,
        "steps": n,
        "score": total,
        "comfort_term": float(0.6 * np.mean(
            [0.0]  # placeholder, replaced below
        )),
        "components": comp,
        "carbon_term": carbon_term,
        "hourly": hourly,
        "daily": daily,
        "n_zones": int(len(meta["zone_temp_indices"])),
        "n_ahus": int(len(meta["temp_indices"])),
    }
    prod = np.asarray([c["normalized_productivity_regret"] for c in tracker.reward_components])
    out["comfort_term"] = float(-0.6 * prod.mean())
    out_path.write_text(json.dumps(out, indent=2))
    print(f"{name} {policy_key} steps={n} score={total:.5f}")
    for k, v in comp.items():
        print(f"  {k:8s} {v['mean_W']:10.0f} W  energy_term={v['energy_term']:8.2f}")
    print(f"  carbon    electric={carbon_term['electric']:.2f} gas={carbon_term['gas']:.2f}")
    print(f"  comfort   {out['comfort_term']:.2f}")
    print("  day  score    gas_W  chill_W  blow_W  comfort  energy  carbon")
    for d, v in daily.items():
        print(
            f"  {d:>3} {v['score']:.5f} {v['gas_W']:8.0f} {v['chiller_W']:8.0f} "
            f"{v['blower_W']:6.0f} {v['comfort_term']:.4f} {v['energy_term']:7.2f} "
            f"{v['carbon_term']:7.2f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Local evaluation runner for the Smart Buildings competition.

Slim replacement for smart_buildings/evaluate.py: no charts, no CSVs, and one
process per scenario so a 30-scenario sweep finishes in minutes instead of
hours. Writes the same results tree layout that score_leaderboard.py reads:

    <out>/<building>/<weather>/<policy>/summary.json

Usage:
    python src/run_eval.py --policies balance --workers 8
    python src/run_eval.py --policies balance --buildings building_train_1 \
        --weathers fairbanks_1 --steps 288
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "starter-kit"
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))

from smart_buildings.smart_control.environment import (  # noqa: E402
    hybrid_action_environment,
)
from smart_buildings.smart_control.utils.scenario_generator import (  # noqa: E402
    SimulationTracker,
)

# Register gin configurables before parsing any config.gin.
from smart_buildings.smart_control.reward import (  # noqa: E402,F401
    electricity_energy_cost,
    natural_gas_energy_cost,
    setpoint_energy_carbon_regret,
)
from smart_buildings.smart_control.simulator import (  # noqa: E402,F401
    air_handler,
    boiler,
    building,
    hot_water_system,
    hvac_floorplan_based,
    pump,
    randomized_arrival_departure_occupancy,
    setpoint_schedule,
    simulator_building,
    simulator_flexible_floor_plan,
    stochastic_convection_simulator,
    weather_controller,
)
from smart_buildings.smart_control.utils import (  # noqa: E402,F401
    bounded_action_normalizer,
    environment_utils,
    observation_normalizer,
)

import gin  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
import policies as policy_module  # noqa: E402

DEFAULT_SCENARIOS = KIT / "smart_buildings" / "training_scenarios"


def load_env(gin_path: Path):
    gin.clear_config()
    with gin.unlock_config():
        gin.parse_config_file(str(gin_path))
    env = hybrid_action_environment.HybridActionEnvironment()
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    return env


def create_meta(env, config_dir: Path) -> dict:
    from smart_buildings.evaluate import create_building_meta_data

    return create_building_meta_data(env, config_dir)


def run_one(job: dict) -> dict:
    """Run one (scenario, policy) pair. Executed in a worker process."""
    config_dir = Path(job["config_dir"])
    policy_key = job["policy"]
    steps = job["steps"]
    os.environ.setdefault("GIN_LOGGING_LEVEL", "error")
    try:
        env = load_env(config_dir / "config.gin")
        tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
        tracker.reset()

        meta = create_meta(env, config_dir)
        cls = policy_module.POLICY_REGISTRY[policy_key]
        pol = cls(meta, env.action_spec())

        rewards: list[float] = []
        occ_sum = 0.0
        prod = energy = carbon = 0.0
        switch = 0.0
        prev_disc = None
        t0 = time.time()
        obs = tracker.last_obs
        for _ in range(steps):
            act = pol.get_action(obs)
            cont = np.asarray(act["continuous_action"], dtype=np.float32)
            disc = np.asarray(act["discrete_action"], dtype=np.int32)
            obs, r, term, trunc, _ = tracker.step(
                {"continuous_action": cont, "discrete_action": disc}
            )
            rewards.append(r)
            if prev_disc is not None:
                switch += float(np.abs(disc - prev_disc).sum())
            prev_disc = disc
            if tracker.reward_components:
                rc = tracker.reward_components[-1]
                prod += rc["normalized_productivity_regret"]
                energy += rc["normalized_energy_cost"]
                carbon += rc["normalized_carbon_emission"]
                occ_sum += rc["total_occupancy"]
            if term or trunc:
                break

        n = len(rewards)
        total = float(np.sum(rewards))
        rc_list = tracker.reward_components
        out = {
            "policy": policy_key,
            "total_reward": total,
            "total_steps": n,
            "avg_reward": total / n if n else 0.0,
            "avg_occupancy": occ_sum / n if n else 0.0,
            "total_normalized_productivity_regret": prod,
            "total_normalized_energy_cost": energy,
            "total_normalized_carbon_emission": carbon,
            "productivity_weight": float(tracker.productivity_weight),
            "energy_weight": float(tracker.energy_weight),
            "carbon_weight": float(tracker.carbon_weight),
            "discrete_switch_sum": switch,
            "num_ahus": len(meta["temp_indices"]),
            "num_zones": len(meta["zone_temp_indices"]),
            "seconds_per_step": (time.time() - t0) / n if n else 0.0,
            "status": "ok",
        }
        if rc_list:
            out["avg_occupancy"] = float(
                np.mean([r["total_occupancy"] for r in rc_list])
            )
        # Free the simulator before the pool reuses this process: a 4-floor
        # building holds several float grids of 1 MB or more each and the box
        # has 16 GB total.
        del tracker, env
        gc.collect()
        return out
    except Exception:  # noqa: BLE001 - report the failure, do not kill the sweep
        return {"policy": policy_key, "status": "error", "error": traceback.format_exc()}


def discover(scenarios_dir: Path, buildings, weathers) -> list[Path]:
    out = []
    for bdir in sorted(scenarios_dir.iterdir()):
        if not bdir.is_dir():
            continue
        if buildings and bdir.name not in buildings:
            continue
        for wdir in sorted(bdir.iterdir()):
            if not (wdir / "config.gin").exists():
                continue
            if weathers and wdir.name not in weathers:
                continue
            out.append(wdir)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs="+", default=["balance"])
    ap.add_argument("--buildings", nargs="*", default=None)
    ap.add_argument("--weathers", nargs="*", default=None)
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "results")
    ap.add_argument("--tag", default="")
    ap.add_argument("--scenarios-dir", type=Path, default=DEFAULT_SCENARIOS)
    args = ap.parse_args(argv)
    args.scenarios_dir = args.scenarios_dir.resolve()
    args.out = args.out.resolve()

    # Scenario config.gin files carry paths relative to the starter kit root
    # (e.g. "smart_buildings/training_scenarios/.../floor_plan.npy").
    os.chdir(KIT)

    dirs = discover(args.scenarios_dir, args.buildings, args.weathers)
    if not dirs:
        raise SystemExit("no scenarios matched")
    for key in args.policies:
        if key not in policy_module.POLICY_REGISTRY:
            raise SystemExit(
                f"unknown policy {key}; have {sorted(policy_module.POLICY_REGISTRY)}"
            )

    jobs = [
        {"config_dir": str(d), "policy": p, "steps": args.steps}
        for d in dirs
        for p in args.policies
    ]
    print(f"{len(jobs)} runs ({len(dirs)} scenarios x {len(args.policies)} policies)")

    t0 = time.time()
    results = [None] * len(jobs)
    by_key: dict[str, list[float]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, job): i for i, job in enumerate(jobs)}
        done = 0
        for fut in as_completed(futures):
            idx = futures[fut]
            res = fut.result()
            results[idx] = res
            done += 1
            job = jobs[idx]
            scen = Path(job["config_dir"])
            entry = dict(res)
            entry["scenario"] = f"{scen.parent.name}/{scen.name}"
            entry["steps_requested"] = job["steps"]
            outdir = args.out / scen.parent.name / scen.name / job["policy"]
            outdir.mkdir(parents=True, exist_ok=True)
            (outdir / "summary.json").write_text(json.dumps(entry, indent=2))
            if res["status"] != "ok":
                print(f"[{done}/{len(jobs)}] ERROR {entry['scenario']}: {res['error']}", flush=True)
                continue
            by_key.setdefault(job["policy"], []).append(abs(res["avg_reward"]))
            print(
                f"[{done}/{len(jobs)}] {entry['scenario']:<34} {res['policy']:<10} "
                f"score={abs(res['avg_reward']):.5f} "
                f"prod={res['total_normalized_productivity_regret']:.0f} "
                f"eng={res['total_normalized_energy_cost']:.0f}",
                flush=True,
            )

    print("\n=== summary ===")
    for pol, vals in by_key.items():
        print(f"{pol:<12} score(MAE) = {np.mean(vals):.5f}  over {len(vals)} scenarios")
    ok = sum(r["status"] == "ok" for r in results)
    print(f"ok={ok}/{len(results)}  wall={time.time()-t0:.0f}s")
    if args.tag:
        (args.out / f"last_run_{args.tag}.json").write_text(
            json.dumps(
                [
                    {
                        "scenario": f"{Path(j['config_dir']).parent.name}/{Path(j['config_dir']).name}",
                        "policy": j["policy"],
                        "score": r.get("avg_reward"),
                        "total_reward": r.get("total_reward"),
                        "steps": r.get("total_steps"),
                        "status": r.get("status"),
                    }
                    for j, r in zip(jobs, results)
                ],
                indent=2,
            )
        )
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

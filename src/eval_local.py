"""Fast deterministic local evaluation harness for NeurIPS 2026 Smart Buildings."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Redirect numba/matplotlib caches to a writable temp dir before importing simulator
_CACHE_ROOT = Path(tempfile.gettempdir()) / "smart_buildings_cache"
for _var, _sub in (("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "matplotlib")):
    _p = _CACHE_ROOT / _sub
    _p.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault(_var, str(_p))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(DATA_ROOT) not in sys.path:
    sys.path.insert(0, str(DATA_ROOT))

from src.controller import AdaptiveMPCPolicy, BaselinePIDController  # noqa: E402


def _load_policy_class(name: str):
    if name == "baseline":
        return BaselinePIDController
    if name == "adaptive_mpc":
        return AdaptiveMPCPolicy
    from smart_buildings.evaluate import POLICY_MAP

    if name not in POLICY_MAP:
        raise ValueError(f"Unknown policy {name!r}. Choose from: ['baseline', {', '.join(POLICY_MAP)}]")
    return POLICY_MAP[name]


def load_training_scenarios(
    buildings: list[str] | None = None,
    weathers: list[str] | None = None,
    limit: int | None = None,
) -> list[tuple[str, Path]]:
    """Return list of (scenario_id, config_gin_path) from training_set.yaml."""
    ts_path = DATA_ROOT / "smart_buildings" / "training_set.yaml"
    with ts_path.open("r", encoding="utf-8") as f:
        pairs = yaml.safe_load(f)["scenarios"]

    scenarios: list[tuple[str, Path]] = []
    for item in pairs:
        b, w = item["building"], item["weather"]
        if buildings and b not in buildings:
            continue
        if weathers and w not in weathers:
            continue
        cfg = DATA_ROOT / "smart_buildings" / "training_scenarios" / b / w / "config.gin"
        if cfg.exists():
            scenarios.append((f"{b}/{w}", cfg))
    if limit is not None:
        scenarios = scenarios[:limit]
    return scenarios


def evaluate_scenario(
    scenario_id: str,
    config_path: Path,
    policy_cls: type[Any],
    max_steps: int = 8640,
) -> dict[str, Any]:
    """Run one scenario deterministically and measure reward breakdown + latency."""
    orig_cwd = Path.cwd()
    try:
        # Scenario config.gin references assets relative to DATA_ROOT
        os.chdir(DATA_ROOT)
        from smart_buildings.evaluate import (
            create_building_meta_data,
            initialize_policy,
            load_hybrid_environment,
            validate_action,
        )

        rel_cfg = config_path.relative_to(DATA_ROOT)
        env = load_hybrid_environment(rel_cfg)
        env.metrics_path = None
        meta = create_building_meta_data(env, rel_cfg.parent)
        action_spec = env.action_spec()
        policy = initialize_policy(policy_cls, meta, action_spec)

        obs, _ = env.reset()
        rewards = []
        comforts = []
        energies = []
        carbons = []
        infer_times = []
        sim_times = []

        for _ in range(max_steps):
            t0 = time.perf_counter()
            raw_action = policy.get_action(obs)
            infer_times.append(time.perf_counter() - t0)

            action = validate_action(raw_action, action_spec)

            t1 = time.perf_counter()
            obs, reward, terminated, truncated, _ = env.step(action)
            sim_times.append(time.perf_counter() - t1)

            _, resp = env.get_reward_info_and_response()
            rewards.append(float(reward))
            comforts.append(float(resp.normalized_productivity_regret))
            energies.append(float(resp.normalized_energy_cost))
            carbons.append(float(resp.normalized_carbon_emission))

            if terminated or truncated:
                break

        mean_reward = float(np.mean(rewards))
        return {
            "scenario": scenario_id,
            "steps": len(rewards),
            "mean_reward": mean_reward,
            "mae_vs_0": -mean_reward,
            "comfort_p": float(np.mean(comforts)),
            "energy_c": float(np.mean(energies)),
            "carbon_e": float(np.mean(carbons)),
            "infer_ms_per_step": float(np.mean(infer_times) * 1000.0),
            "sim_ms_per_step": float(np.mean(sim_times) * 1000.0),
        }
    finally:
        os.chdir(orig_cwd)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local evaluation harness for Smart Buildings 2026.")
    parser.add_argument("--policy", default="baseline", help="Policy name: baseline, pid_water, pid, fixed_setpoint, bang_bang, all_off")
    parser.add_argument("--buildings", nargs="*", default=None, help="Filter building names (e.g. building_train_1)")
    parser.add_argument("--weathers", nargs="*", default=None, help="Filter weather names (e.g. fairbanks_1)")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of scenarios")
    parser.add_argument("--steps", type=int, default=8640, help="Max steps per scenario (default: 8640)")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    policy_cls = _load_policy_class(args.policy)
    scenarios = load_training_scenarios(args.buildings, args.weathers, args.limit)
    if not scenarios:
        raise RuntimeError("No matching scenarios found.")

    print(f"Evaluating policy={args.policy!r} on {len(scenarios)} scenario(s) (max_steps={args.steps})...")
    results = []
    for sid, cfg in scenarios:
        res = evaluate_scenario(sid, cfg, policy_cls, max_steps=args.steps)
        results.append(res)
        print(
            f"  {sid:32s} | steps={res['steps']:4d} | r={res['mean_reward']:+.5f} "
            f"(p={res['comfort_p']:+.5f}, c={res['energy_c']:.5f}, e={res['carbon_e']:.5f}) "
            f"| infer={res['infer_ms_per_step']:.3f} ms/step"
        )

    agg = {
        "policy": args.policy,
        "num_scenarios": len(results),
        "mean_reward": float(np.mean([r["mean_reward"] for r in results])),
        "mae_vs_0": float(np.mean([r["mae_vs_0"] for r in results])),
        "mean_comfort_p": float(np.mean([r["comfort_p"] for r in results])),
        "mean_energy_c": float(np.mean([r["energy_c"] for r in results])),
        "mean_carbon_e": float(np.mean([r["carbon_e"] for r in results])),
        "mean_infer_ms_per_step": float(np.mean([r["infer_ms_per_step"] for r in results])),
        "mean_sim_ms_per_step": float(np.mean([r["sim_ms_per_step"] for r in results])),
        "scenarios": results,
    }
    print("\n=== Aggregate ===")
    print(
        f"  MAE vs 0       : {agg['mae_vs_0']:.5f} (mean r_t = {agg['mean_reward']:+.5f})\n"
        f"  Breakdown      : comfort p_t={agg['mean_comfort_p']:+.5f}, "
        f"energy c_t={agg['mean_energy_c']:.5f}, carbon e_t={agg['mean_carbon_e']:.5f}\n"
        f"  Inference time : {agg['mean_infer_ms_per_step']:.3f} ms/step "
        f"(sim: {agg['mean_sim_ms_per_step']:.3f} ms/step)"
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(agg, indent=2), encoding="utf-8")
        print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()

"""Probe one scenario with one policy: mode histogram, per-step cost sources."""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "starter-kit"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(KIT))
os.chdir(KIT)

from smart_buildings.smart_control.utils.scenario_generator import (  # noqa: E402
    SimulationTracker,
)
from run_eval import create_meta, load_env  # noqa: E402
import policies  # noqa: E402

scen_name, weather, policy_key = sys.argv[1], sys.argv[2], sys.argv[3]
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 8640
scen = KIT / "smart_buildings" / "training_scenarios" / scen_name / weather
env = load_env(scen / "config.gin")
tracker = SimulationTracker(env, capture_snapshots=False)
tracker.reset()
meta = create_meta(env, scen)
pol = policies.POLICY_REGISTRY[policy_key](meta, env.action_spec())

modes = Counter()
rewards = []
comp = {"prod": 0.0, "energy": 0.0, "carbon": 0.0}
occ_now = 0
worst = []
obs = tracker.last_obs
for step in range(steps):
    if hasattr(pol, "_mode"):
        modes[pol._mode(obs)] += 1
    act = pol.get_action(obs)
    obs, r, term, trunc, _ = tracker.step(
        {
            "continuous_action": np.asarray(act["continuous_action"], dtype=np.float32),
            "discrete_action": np.asarray(act["discrete_action"], dtype=np.int32),
        }
    )
    rewards.append(r)
    rc = tracker.reward_components[-1]
    comp["prod"] += rc["normalized_productivity_regret"]
    comp["energy"] += rc["normalized_energy_cost"]
    comp["carbon"] += rc["normalized_carbon_emission"]
    if rc["total_occupancy"] > 0:
        occ_now += 1
    worst.append((r, step, rc["normalized_productivity_regret"], rc["total_occupancy"]))
    if term or trunc:
        break

n = len(rewards)
print(f"{scen_name}/{weather} {policy_key} steps={n}")
print(f"modes={dict(modes)}  steps_with_occupants={occ_now}")
print(f"total_reward={np.sum(rewards):.2f}  score={abs(np.mean(rewards)):.5f}")
for k, v in comp.items():
    print(f"  {k:7s} sum={v:9.2f}  per-step={v/n:+.6f}  weighted={v/n*0.2:.6f}")
worst.sort(key=lambda x: x[0])
print("worst steps (r, step, prod_regret, occupancy):")
for w in worst[:5]:
    print("   ", f"{w[0]:+.5f}", w[1], f"{w[2]:+.4f}", f"{w[3]:.2f}")

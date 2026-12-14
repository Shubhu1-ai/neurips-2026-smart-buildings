"""Inspect one scenario: metadata, first observations, and policy decisions."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "starter-kit"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(KIT))

import os

os.chdir(KIT)

from run_eval import create_meta, load_env  # noqa: E402

scen = KIT / "smart_buildings" / "training_scenarios" / sys.argv[1] / sys.argv[2]
env = load_env(scen / "config.gin")
obs, _ = env.reset()
meta = create_meta(env, scen)

print("comfort_window", meta["comfort_temp_window"])
print("eco_window", meta["eco_temp_window"])
print("morning/evening", meta["morning_start_hour"], meta["evening_start_hour"])
print("n_obs", len(obs), "n_ahu", len(meta["temp_indices"]), "n_zones", len(meta["zone_temp_indices"]))
print("zone_act sample", list(meta["zone_action_indices"].items())[:2])
print("action_norm", {k: v for k, v in list(meta["action_normalization_metadata"].items())[:6]})

names = list(meta["observation_field_names"])
print("\n-- all field names --")
print(names)

print("\n-- first obs values for a few fields --")
for n in [
    "comfort_mode_now",
    "comfort_mode_soon",
    "num_occupants",
    "hod_sin_000",
    "hod_cos_000",
    "dow_sin_000",
    "dow_cos_000",
]:
    if n in names:
        print(f"{n:24s} {float(obs[names.index(n)]):+.4f}")

for i, n in enumerate(names):
    if "zone_air_temperature" in n or "setpoint_sensor" in n:
        print(f"{n:60s} {float(obs[i]):.4f}")

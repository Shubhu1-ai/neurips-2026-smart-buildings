"""Probe: did the per-zone band inset actually shrink, and where.

Runs one scenario with controller v2 and prints the final per-zone inset on each
side of the band, plus the score split, so a null result can be read as "the
lever is inert" rather than "the loop refused to use the lever".

Usage:
    python scripts/probe_margins.py <scenarios_dir> <building> <weather> [steps]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT / "starter-kit")

import run_eval  # noqa: E402

from mv2_policy import AdaptiveBandPolicy  # noqa: E402


def main(argv):
    # resolve before chdir, or a relative path picks up the kit root twice
    scen_dir = Path(argv[1])
    if not scen_dir.is_absolute():
        scen_dir = (ROOT / scen_dir).resolve()
    building, weather = argv[2], argv[3]
    steps = int(argv[4]) if len(argv) > 4 else 576
    config_dir = scen_dir / building / weather

    env = run_eval.load_env(config_dir / "config.gin")
    tracker = run_eval.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    tracker.reset()
    meta = run_eval.create_meta(env, config_dir)
    pol = AdaptiveBandPolicy(meta, env.action_spec())

    obs = tracker.last_obs
    rewards = []
    for _ in range(steps):
        act = pol.get_action(obs)
        obs, r, term, trunc, _ = tracker.step(
            {
                "continuous_action": np.asarray(act["continuous_action"], dtype=np.float32),
                "discrete_action": np.asarray(act["discrete_action"], dtype=np.int32),
            }
        )
        rewards.append(r)
        if term or trunc:
            break

    lo, hi = pol.comfort_lo, pol.comfort_hi
    ml, mh = pol._margin_lo, pol._margin_hi
    print(f"scenario {building}/{weather}  steps={len(rewards)}  "
          f"score={abs(float(np.mean(rewards))):.5f}")
    print(f"  band [{lo:.2f}, {hi:.2f}]  zones={pol.n_zone}  holding steps={pol._n_hold}")
    print(f"  margin_lo  min={ml.min():.3f} mean={ml.mean():.3f} max={ml.max():.3f}  "
          f"(base {pol.margin_lo_base})")
    print(f"  margin_hi  min={mh.min():.3f} mean={mh.mean():.3f} max={mh.max():.3f}  "
          f"(base {pol.margin_hi_base})")
    at_floor_lo = int((ml <= pol.margin_min + 1e-9).sum())
    at_floor_hi = int((mh <= pol.margin_min + 1e-9).sum())
    at_cap_lo = int((ml >= pol.margin_lo_base - 1e-9).sum())
    at_cap_hi = int((mh >= pol.margin_hi_base - 1e-9).sum())
    print(f"  at floor: lo {at_floor_lo}/{pol.n_zone}  hi {at_floor_hi}/{pol.n_zone}")
    print(f"  at cap:   lo {at_cap_lo}/{pol.n_zone}  hi {at_cap_hi}/{pol.n_zone}")
    print(f"  mean band error (K): lo {pol._err_lo.mean():.4f}  hi {pol._err_hi.mean():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

"""Copy already-generated scenarios into another scenario root, fixing the paths.

Why this exists: `run_eval.py` reads one scenario root, so a paired test (the same
buildings on their shipped weather and on a harder one) has to live in one tree.
This copies a scenario directory and rewrites the `training_scenarios/` prefix in
its `config.gin` and `config.yaml` to the target root, so the copied scenario
reads its own floor plan instead of the original.

Usage:
    python scripts/make_mix_set.py <target> <src_root> <building> <weather> [...]

Example:
    python scripts/make_mix_set.py starter-kit/smart_buildings/mix_v1 \
        starter-kit/smart_buildings/training_scenarios \
        building_train_8 denver_6 building_train_7 denver_5
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) < 5 or (len(argv) - 3) % 2:
        print(__doc__)
        return 2
    target = Path(argv[1])
    src_root = Path(argv[2])
    pairs = list(zip(argv[3::2], argv[4::2]))
    src_name = src_root.name
    dst_name = target.name

    for building, weather in pairs:
        src = src_root / building / weather
        dst = target / building / weather
        if not src.exists():
            print(f"MISSING source {src}")
            return 1
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        for cfg in dst.glob("config.*"):
            if cfg.suffix not in (".gin", ".yaml"):
                continue
            text = cfg.read_text(encoding="utf-8")
            new = text.replace(f"{src_name}/{building}/{weather}", f"{dst_name}/{building}/{weather}")
            new = new.replace(f"{src_name}\\{building}/{weather}", f"{dst_name}/{building}/{weather}")
            if new != text:
                cfg.write_text(new, encoding="utf-8")
        print(f"copied {src} -> {dst}")

    print(f"{len(pairs)} scenario(s) staged in {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

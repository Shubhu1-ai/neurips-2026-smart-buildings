"""Rewrite backslashes to forward slashes in generated scenario configs.

gin reads a backslash as an escape character, so a generated `config.gin` that
contains `smart_buildings\\tail_v1\\...` resolves `\\t` and `\\f` and the run dies
with `OSError: Invalid argument` before step 1. The generator writes native
Windows separators; every scenario that has been run from this repo uses forward
slashes. This fixes a generated tree in place and prints what it changed.

Usage: python scripts/fix_gin_paths.py starter-kit/smart_buildings/tail_v1
"""

from __future__ import annotations

import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    roots = [Path(p) for p in argv[1:]]
    if not roots:
        print("give at least one scenario directory")
        return 2
    changed = 0
    for root in roots:
        for cfg in list(root.rglob("config.gin")) + list(root.rglob("config.yaml")):
            text = cfg.read_text(encoding="utf-8")
            if "\\" not in text:
                continue
            cfg.write_text(text.replace("\\", "/"), encoding="utf-8")
            changed += 1
            print(f"fixed {cfg}")
    print(f"{changed} file(s) rewritten")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

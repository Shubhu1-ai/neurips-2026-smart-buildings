"""Assemble a self-contained Kaggle submission notebook from a policy file.

    python scripts/build_notebook.py src/mi_policy.py ModelInversionPolicy mi

Optional extra sources are joined in before the main file, so a subclass can
ship in one cell:

    python scripts/build_notebook.py src/mv2_policy.py EarlyRecoveryPolicy \
        mv2-early src/mi_policy.py

Writes out/kernel/<slug>/<slug>.ipynb plus kernel-metadata.json, ready for
`kaggle kernels push`. The notebook must not import anything from this repo:
the competition runtime only has the competition data and the Kaggle image.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

src_path, class_name, slug = sys.argv[1], sys.argv[2], sys.argv[3]
extra = sys.argv[4:]
parts = [
    (ROOT / p).read_text(encoding="utf-8") for p in [*extra, src_path]
]
code = "\n\n".join(parts)

# Drop every import that points at this repo or at the competition runtime:
# the cell must stand alone. Bases are concatenated into the same cell.
code = re.sub(
    r"^\s*from (smart_buildings_inference_server|smart_buildings|mi_policy|"
    r"mv2_policy|policies|mi_variants) import .*$",
    "",
    code,
    flags=re.M,
)
# One future import at the very top; a second one further down is a SyntaxError.
code = re.sub(r"^\s*from __future__ import .*$", "", code, flags=re.M)
code = "from __future__ import annotations\n" + code.lstrip("\n")

SETUP = '''import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

_CANDIDATE_ROOTS = [
    Path("/kaggle/input/neurips-2026-smart-buildings"),
    Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
    Path("../data/comp"),
    Path("data/comp"),
]
COMP_DATA_DIR = next(
    (p.resolve() for p in _CANDIDATE_ROOTS if (p / "kaggle_evaluation").is_dir()), None
)
if COMP_DATA_DIR is None:
    raise FileNotFoundError("competition data folder with kaggle_evaluation/ not found")
sys.path.insert(0, str(COMP_DATA_DIR / "kaggle_evaluation"))
sys.path.insert(0, str(COMP_DATA_DIR))

from smart_buildings_inference_server import Policy, SmartBuildingsInferenceServer
'''

RUN = '''server = SmartBuildingsInferenceServer(__CLASS__)
if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
    server.run()
else:
    server.run(competition_data_folder=str(COMP_DATA_DIR))
'''.replace("__CLASS__", class_name)

nb = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Smart Buildings — submission\n",
                f"Policy class `{class_name}`, built from `{src_path}`.\n",
            ],
        },
        {"cell_type": "code", "metadata": {}, "source": SETUP.splitlines(True), "outputs": [], "execution_count": None},
        {
            "cell_type": "code",
            "metadata": {},
            "source": code.splitlines(True),
            "outputs": [],
            "execution_count": None,
        },
        {"cell_type": "code", "metadata": {}, "source": RUN.splitlines(True), "outputs": [], "execution_count": None},
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

outdir = ROOT / "out" / "kernel" / slug
outdir.mkdir(parents=True, exist_ok=True)
(outdir / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
meta = {
    "id": f"shubhambollu/{slug}",
    "title": slug.replace("-", " ").title(),
    "code_file": f"{slug}.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["neurips-2026-smart-buildings"],
    "kernel_sources": [],
}
(outdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(f"wrote {outdir}/{slug}.ipynb and kernel-metadata.json")

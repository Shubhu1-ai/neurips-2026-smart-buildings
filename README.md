# NeurIPS 2026 Smart Buildings

Building-agnostic HVAC controllers for the [Kaggle Smart Buildings Competition](https://www.kaggle.com/competitions/neurips-2026-smart-buildings). The controllers balance occupied-zone comfort, energy cost, and carbon emissions at five-minute intervals.

## Run locally

Download the competition starter kit from Kaggle and extract it so that `data/smart_buildings/training_set.yaml` and `data/kaggle_evaluation/` exist. From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/eval_local.py --policy baseline --buildings building_train_1 --steps 500
```

## Project files

- `src/controller.py` implements the baseline PID policy and experimental forecast-based policy.
- `src/sysid.py` fits an online thermal model per zone.
- `src/eval_local.py` runs deterministic local evaluations and optionally saves JSON metrics with `--out`.
- `notebooks/baseline_submission.ipynb` is the self-contained Kaggle baseline entry.
- `PROJECT_NOTES.md` documents the observation and action interfaces.

The local adaptive run recorded a mean absolute reward of **0.11226** across 30 training scenarios of 8,640 steps each. See `adaptive_full.json` for the scenario breakdown. This is a training benchmark for the experimental policy.

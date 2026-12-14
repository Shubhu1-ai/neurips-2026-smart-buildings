# Intelligent HVAC Control for Smart Buildings

A controller for the [Kaggle NeurIPS 2026 Smart Buildings
competition](https://www.kaggle.com/competitions/neurips-2026-smart-buildings).
It sets the heating and cooling setpoints every five minutes to keep occupied
zones comfortable at low energy cost and low carbon.

![The controller and the building in a closed loop](docs/images/hvac-architecture.png)

*The picture shows the loop: weather and building data go to a thermal
forecast, the controller sets the setpoints, and the simulator returns an
energy and comfort score.*

## Results

Lower is better. All numbers below were measured.

| measurement | value |
|---|---|
| v2 controller `mv2_early`, local held-out mean, 6 scenarios, 8,640 steps | **0.00751** |
| earlier controller `mi`, same scenarios and steps | 0.00766 |
| gain of the v2 controller | 2.0% |
| public leaderboard, submission ref 59828881 | 0.01086 |
| rank on 2026-12-14 | 801 of 1,059 |
| top-10 line on 2026-12-14 | 0.00857 |

We are not in the top 10. The gap is still large: 0.01086 against 0.00857.
The local gain of 2.0% became only 0.46% on the leaderboard. The hidden
scenarios cost about 1.45 times the local ones.

## How it works

- The controller reads the building state at each step: zone temperatures,
  the comfort band, the weather forecast and the energy price.
- It predicts what each candidate action will do to the zones over the next
  hours, using a simple model of the plant.
- It picks the action with the lowest cost. Cost is energy plus a penalty for
  a zone outside its comfort band.
- A safety rule keeps every zone inside its comfort limits, and the morning
  recovery starts early so the zones are ready before people arrive.

## Repo layout

- `src/` the controllers and the local scorer. `mv2_policy.py` holds the
  submitted `EarlyRecoveryPolicy`. `mi_policy.py` holds the earlier
  model-inversion policy it builds on. `policies.py` holds the rule-based
  baselines. `run_eval.py` scores a policy on many scenarios in parallel.
  `src/owner_kernels/` holds the two kernel notebooks as sent to Kaggle.
- `docs/` the notes: `BEST.md` (scores and submission log), `EXPERIMENTS.md`
  (every measured test), `CONTROLLER_V2.md` (the design), `COMPETITION.md`
  (the rules), `RUNBOOK.md` (how to run), `images/` (this picture).
- `notebooks/` the self-contained Kaggle notebook for the first baseline.
- `scripts/` small tools that built the kernel notebook and the result tables.

## How to run

From the repository root, in Git Bash on Windows:

```
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pip install -e ./starter-kit
```

Score the v2 controller on the held-out scenarios at full length:

```
.venv/Scripts/python.exe -u src/run_eval.py --policies mv2_early --workers 3 \
  --steps 8640 --scenarios-dir starter-kit/smart_buildings/heldout_v2 \
  --out out/r3_held_full
```

That took about 40 minutes on this laptop. Each scenario writes
`out/r3_held_full/<building>/<weather>/mv2_early/summary.json`.

Build a Kaggle notebook from a policy file:

```
.venv/Scripts/python.exe scripts/build_notebook.py src/mv2_policy.py \
  EarlyRecoveryPolicy smart-buildings-mv2-early
```

The scoring command and the notebook build command are the ones used here. The
install lines come from `docs/RUNBOOK.md` and I did not run them again.

## Status and limits

- The scores come from a simulator, not from a real building. Nothing has run
  on real hardware.
- The hidden set holds other buildings and other weather. The controller loses
  about 45% when it meets them, and that loss is the main open problem.
- The work runs on one laptop: 16 GB of RAM, three workers at most, and one
  6-scenario sweep takes hours. A 30-scenario sweep takes 2 to 4 hours.
- The controller is one design line. Three changes were measured and rejected
  (later night start, night gas, price-aware cooling).
- The team has made 4 submissions in total. Kaggle allows 5 per day.

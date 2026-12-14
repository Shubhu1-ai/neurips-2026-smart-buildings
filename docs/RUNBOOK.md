# Runbook

Everything lives on D:

    D:\Buff_AI\smart-buildings
      .venv            python 3.12 + starter kit + kaggle CLI (token read from
                       C:\Users\shubh\.kaggle\access_token, never printed)
      .pythons         uv-managed cpython 3.12
      starter-kit      smart-buildings-2026/starter-kit clone (simulator)
      data/comp        competition data (kaggle_evaluation + evaluation scenarios)
      data/lb          public leaderboard CSV
      src/policies.py  my rule-based policies (balance, smart, ablations)
      src/mi_policy.py owner's model-inversion policy, extracted unchanged
      src/run_eval.py  parallel local scorer
      out/results_*    results trees, one summary.json per scenario and policy
      docs/            this documentation

## Environment

    cd /d/Buff_AI/smart-buildings
    export UV_PYTHON_INSTALL_DIR=/d/Buff_AI/smart-buildings/.pythons
    export UV_CACHE_DIR=/d/Buff_AI/smart-buildings/.uvcache
    uv pip install --python .venv/Scripts/python.exe -e ./starter-kit kaggle six

Kaggle CLI auth: `export KAGGLE_API_TOKEN="$(tr -d '\r\n' < /c/Users/shubh/.kaggle/access_token)"`.

## Score a policy

    .venv/Scripts/python.exe -u src/run_eval.py --policies mi --workers 3 \
        --out /d/Buff_AI/smart-buildings/out/results_mi

The runner `chdir`s into the starter kit because the scenario `config.gin` files
carry paths relative to it. Results stream to `<out>/<building>/<weather>/<policy>/summary.json`.

Then score the tree against the shipped baselines:

    .venv/Scripts/python.exe starter-kit/score_leaderboard.py out/results_mi --policy mi --expect 30

## Machine limits (measured)

* 16 GB RAM total. One 30-day episode holds one simulator: about 2.5 GB while
  a building is loaded. Three workers is the safe maximum; five thrashes the
  page file and everything slows to about half speed. The owner's own jobs run
  on this PC too, so check `Get-Process python` before starting a sweep and
  never kill a process you did not start.
* One full episode takes 12-25 minutes of wall time depending on load, so a
  30-scenario sweep is 2-4 hours at 3 workers. Plan sweeps, do not run them
  casually.

## Kaggle

    export KAGGLE_API_TOKEN=...
    .venv/Scripts/kaggle.exe competitions submissions -c neurips-2026-smart-buildings
    .venv/Scripts/kaggle.exe competitions leaderboard neurips-2026-smart-buildings --download -p data/lb

Build a submission notebook from a policy file:

    .venv/Scripts/python.exe scripts/build_notebook.py src/mi_policy.py ModelInversionPolicy smart-buildings-mi-v1

That writes `out/kernel/smart-buildings-mi-v1/` with the notebook and
`kernel-metadata.json` (competition data attached, internet off). Push with
`kaggle kernels push -p out/kernel/smart-buildings-mi-v1`, then submit the
resulting version from the Kaggle UI. 5 submissions per day, at most 2 used.

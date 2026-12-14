# Smart Buildings (neurips-2026-smart-buildings) — facts

Source: competition Overview/Data tabs, starter kit README, starter kit code.

## Task
Train ONE control policy. It runs unchanged on unseen buildings and unseen
weather. No test CSV and no labels: you submit a Kaggle notebook that the
organizers re-run against hidden scenarios.

## Score
Per step, 5-minute steps, 8,640 steps = 30 days per scenario:

    r = 0.6*p - 0.2*c - 0.2*e

* `p` = comfort regret, 0 when every occupied zone is inside its comfort band,
  negative otherwise. Linear up to 5 K outside the band, then quadratic and
  unbounded. Summed over zones, weighted by each zone's occupancy (not area).
* `c` = normalised energy cost (electricity + gas), `e` = normalised carbon.
* `r <= 0` always.

Leaderboard metric = mean over scenarios of `|mean per-step reward|`.
Lower is better. Final score = mean over 6 unseen buildings x 5 unseen weather
stations = 30 scenarios. Deterministic: each pair is run once.

Important consequence: an unoccupied zone costs nothing in `p`. Idling an empty
building is free, and conditioning it is pure cost.

## Observation
Flat float vector, length varies by building (352 for building_train_1, 271 for
building_train_8). Named per element by
`building_meta_data["observation_field_names"]`:

* per zone (`VAV_n_...`): `zone_air_temperature_sensor` (NORMALISED),
  `zone_air_heating_temperature_setpoint_sensor` (raw K),
  `zone_air_cooling_temperature_setpoint_sensor` (raw K),
  `supply_air_damper_percentage_command`,
  `reheat_valve_percentage_command`, `supply_air_flowrate_setpoint`
* per AHU (`ahs_...`): supply air temperature, static pressure, airflow,
  recirculation, cooling requests, fan status, outside air temperature
* hot water system: supply water temperature, setpoint
* building: `comfort_mode_now`, `comfort_mode_soon`, `num_occupants`
  (normalised), `hod_sin_000`/`hod_cos_000`, `dow_sin_000`/`dow_cos_000`

Zone temperature is normalised; setpoint sensors are raw kelvin. Use
`building_meta_data["observation_normalization_metadata"]` to denormalise.

## Action
Hybrid. For K air handlers and V zones:

* `discrete_action` int32 (K+1): run command per AHU, then the hot-water pump.
* `continuous_action` float32 (3K+2+2V) in [-1, 1], INTERLEAVED per AHU:
  `[temp_0, pressure_0, recirc_0, temp_1, ...]`, then the two water entries,
  then the zone entries. Read `temp_indices`, `pressure_indices`,
  `recirculation_indices`, `water_indices`, `zone_action_indices` from the
  metadata. Never assume the layout.

Native ranges (all scenarios checked): supply air temperature 285-305 K, static
pressure 0-2000 Pa, recirculation 0-1, water temperature per config, damper and
reheat valve 0-1.

**Zero is the middle of each range, not off.** An unwritten slot is a half-open
damper, not a shut one.

## Plant facts that decide the controller
* The AHU can only cool: `supply air = min(mixed air, setpoint)`. All heat comes
  from the VAV reheat coils, fed by the hot-water loop.
* The supply air temperature action is inert when outside air is below -6.8 C
  (0% of hours in singapore/phoenix/atlanta, 3.8% denver, 31.5% fairbanks).
* Ventilation floors are enforced by the simulator: a running AHU holds a
  minimum static pressure, recirculation <= 70%, every damper >= 10% open.
* Buildings start at 294 K. Comfort band 294-297 K for building_train_1.
* Comfort band sensors stay 294/297 K all day: the band in the reward does NOT
  narrow at night, but its weight (occupancy) goes to zero.

## Submission
Notebook, CPU <= 9 h, no internet. Pattern:

```python
from smart_buildings_inference_server import Policy, SmartBuildingsInferenceServer
class MyPolicy(Policy):
    def get_action(self, obs): return {"continuous_action": ..., "discrete_action": ...}
server = SmartBuildingsInferenceServer(MyPolicy)
if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
    server.run()
else:
    server.run(competition_data_folder=str(COMP_DATA_DIR))
```

5 submissions per day.

## Local loop
Starter kit (github.com/smart-buildings-2026/starter-kit) has the same
simulator, the 30 training scenarios (6 buildings x 5 weather), the baselines
and `baseline_returns.json`.

This repo uses `src/run_eval.py` (parallel, no charts) instead of
`smart_buildings/evaluate.py` (serial, plots): 30 scenarios x 1 policy takes
about 45-60 min on 4 workers, because one 30-day episode is about 10-13 min and
each worker holds one simulator (16 GB total, so keep workers <= 5).

Score a results tree with the kit's ruler, which also prints the shipped
baselines on the same scenarios:

    python starter-kit/score_leaderboard.py out/results --policy balance --expect 30

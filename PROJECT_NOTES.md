# NeurIPS 2026 Smart Buildings — Project Notes

## 1. Data & Starter Kit Layout (`data/`)
- `data/smart_buildings/` — Simulator, scenario configs, baselines, and local evaluation:
  - `training_set.yaml`: 30 scenarios (6 buildings × 5 weather stations, 1 strip per station: `atlanta`, `denver`, `fairbanks`, `phoenix`, `singapore`).
  - `buildings/`: 6 YAML building definitions (`building_train_1`, `2`, `4`, `5`, `7`, `8`).
  - `training_scenarios/<building>/<weather>/`: Generated `config.gin`, `floor_plan.npy`, `zone_map.npy` for all 30 training scenarios.
  - `evaluation_scenarios/building_train_1/`: Single held-out-format example scenario (`building_train_1/fairbanks_1`) for `kaggle_evaluation` local gateway smoke-testing.
  - `baselines/`: `all_off.py`, `bang_bang.py`, `fixed_setpoint.py`, `pid.py`, `pid_plus.py` (`PIDWaterResetPolicy`), and `transfer_policy.py`.
  - `evaluate.py`, `run_environment.py`, `run_scenario_generator.py`.
- `data/kaggle_evaluation/` — Competition evaluation server & gateway:
  - `smart_buildings_inference_server.py`: `Policy` ABC and `SmartBuildingsInferenceServer`.
  - `gateway.py`: `SmartBuildingsGateway` (runs episodes of 8,640 steps × 300 s = 30 days and writes `submission.parquet`).

---

## 2. Policy Interface & Variable Building Sizes
Every submission implements a class with the exact interface used by both `evaluate.py` and `SmartBuildingsInferenceServer`:
```python
class MyPolicy:
    def __init__(self, building_meta_data: dict, action_spec: gymnasium.spaces.Dict):
        ...
    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "continuous_action": ...,  # float32, shape (3K + 2 + 2V,), bounds [-1.0, 1.0]
            "discrete_action": ...,    # int32,   shape (K + 1,),       bounds {0, 1}
        }
```
A fresh policy instance is constructed on Turn 1 of each scenario (when `info["building_meta_data"]` arrives); no state can be carried across scenarios.

### `building_meta_data` Keys
Static metadata provided once per scenario at `__init__`:
- **Action dimensions & index maps** (handle variable `K` AHUs and `V` zones without hardcoding offsets):
  - `n_discrete_action` (`int`): `K + 1`
  - `n_continuous_action` (`int`): `3K + 2 + 2V`
  - `temp_indices` (`list[int]`, len `K`): continuous indices for AHU supply air temperature setpoints.
  - `pressure_indices` (`list[int]`, len `K + 1`): first `K` are AHU static pressure setpoints; last entry (`[-1]`) is HWS differential pressure setpoint.
  - `recirculation_indices` (`list[int]`, len `K`): continuous indices for AHU recirculation fraction commands.
  - `water_indices` (`list[int]`, len `1`): continuous index for HWS supply water temperature setpoint.
  - `zone_action_indices` (`dict[str, dict[str, int]]`): maps `"VAV_<id>"` → `{"supply_air_damper_percentage_command": idx, "reheat_valve_percentage_command": idx}`.
- **Building & schedule structure**:
  - `ahu_zone_assignments` (`dict[str, list[str]]`): maps `"ahu_1"`, ... to lists of `"room_<id>"` (corresponding VAV is `"VAV_<id>"`).
  - `zone_temp_indices` (`list[int]`): indices of zone temperature sensors in `obs`.
  - `observation_field_names` (`list[str]`): exact name of each element in `obs` (e.g., 352 fields for `building_train_1` with 4 AHUs & 39 VAVs; 271 for `building_train_8`).
  - `floor_plan`, `zone_map` (`np.ndarray`, 2D float64 grids), `num_floors` (`int`).
  - `morning_start_hour`, `evening_start_hour` (`int`), `comfort_temp_window` (`(low_K, high_K)`, e.g. `(294.0, 297.0)`), `eco_temp_window` (`(low_K, high_K)`, e.g. `(289.0, 298.0)`), `time_zone`, `holidays`.
- **Normalization constants**:
  - `observation_normalization_metadata`: dict of `{field_suffix: {"sample_mean": ..., "sample_variance": ..., "sample_std": ...}}`.
  - `action_normalization_metadata`: dict of `{actuator_name: {"min_native_value": ..., "max_native_value": ..., "min_normalized_value": -1.0, "max_normalized_value": 1.0}}`.

---

## 3. Observation Space (`obs: np.ndarray`, `float32`)
Flat 1D vector indexed via `building_meta_data["observation_field_names"]`:
1. **Per-Zone (`VAV_<id>_*`, 6 fields per VAV)**:
   - `zone_air_temperature_sensor` (normalized: `(T_K - 295.0) / 5.0` per `observation_normalization_metadata`)
   - `zone_air_heating_temperature_setpoint_sensor` (raw Kelvin)
   - `zone_air_cooling_temperature_setpoint_sensor` (raw Kelvin)
   - `supply_air_damper_percentage_command`
   - `reheat_valve_percentage_command`
   - `supply_air_flowrate_setpoint`
2. **Per-AHU (`ahs_ahu_<k>_*`, 15 fields per AHU)**:
   - `outside_air_temperature_sensor` (normalized: `(T_K - 295.0) / 10.0`), `outside_air_flowrate_sensor`
   - `supply_air_temperature_sensor`, `supply_air_temperature_setpoint`
   - `supply_air_static_pressure_sensor`, `supply_air_static_pressure_setpoint`
   - `supply_air_flowrate_sensor`, `supply_air_flowrate_setpoint`
   - `recirculation_percentage_command`, `cooling_request_count`
   - `supervisor_run_command`, `supply_fan_run_command`, `supply_fan_speed_percentage_command`, `discharge_fan_speed_percentage_command`, `exhaust_fan_run_command`
3. **Hot-Water System (`hws_*`, 7 fields)**:
   - `hws_supply_water_temperature_sensor`, `hws_supply_water_temperature_setpoint`
   - `hws_differential_pressure_sensor`, `hws_differential_pressure_setpoint`
   - `hws_heating_request_count`, `hws_run_status`, `hws_supervisor_run_command`
4. **Time & Occupancy (51 fields)**:
   - `hod_cos_000..011`, `hod_sin_000..011` (12 harmonics each for hour-of-day)
   - `dow_cos_000..011`, `dow_sin_000..011` (12 harmonics each for day-of-week)
   - `comfort_mode_now`, `comfort_mode_soon`, `num_occupants`
5. **Energy & Carbon Prices**:
   - **Not exposed in `obs`**. Energy and carbon costs are computed internally by `SetpointEnergyCarbonRegretFunction` inside the simulator.
   - **No station/building ID** is exposed in `obs` or `building_meta_data` (must infer climate from `outside_air_temperature_sensor` and building thermal response).

---

## 4. Action Space & Plant Physics
- **Discrete (`int32`, shape `(K + 1,)`, values `{0, 1}`)**:
  - Indices `0..K-1`: AHU `1..K` supervisor run commands (`0` = off, `1` = on).
  - Index `K` (`-1`): Hot-water system / pump run command (`0` = off, `1` = on).
- **Continuous (`float32`, shape `(3K + 2 + 2V,)`, values in `[-1.0, 1.0]`)**:
  - AHU supply air temp setpoint: `[285.0, 305.0]` K (AHU can **only cool**: `T_supply = min(T_mixed, T_setpoint)`).
  - AHU static pressure setpoint: `[0.0, 2000.0]` Pa (floored at `200 Pa` when AHU is on).
  - AHU recirculation fraction: `[0.0, 1.0]` (capped at `0.70` by the simulator).
  - HWS supply water temp setpoint (`water_indices[0]`): `[310.0, 350.0]` K (nominal).
  - HWS differential pressure (`pressure_indices[-1]`): `[0.0, 20.0]` (nominal).
  - Per-VAV damper (`supply_air_damper_percentage_command`): `[0.0, 1.0]` (floored at `0.10` open).
  - Per-VAV reheat valve (`reheat_valve_percentage_command`): `[0.0, 1.0]` (all heating comes from VAV reheat coils fed by the hot-water loop).

---

## 5. Scoring & Kaggle Submission Format
- **Per-step reward**:
  $$r_t = \frac{0.6 \cdot p_t - 0.2 \cdot c_t - 0.2 \cdot e_t}{0.6 + 0.2 + 0.2} \in (-\infty, 0]$$
  where $p_t \le 0$ is `normalized_productivity_regret` (linear shortfall up to 5 K outside deadband, unbounded quadratic beyond 5 K, weighted by zone occupancy), $c_t \ge 0$ is `normalized_energy_cost`, and $e_t \ge 0$ is `normalized_carbon_emission`.
- **Submission format (`submission.parquet`)**:
  - Generated automatically by `SmartBuildingsGateway` when your notebook runs `SmartBuildingsInferenceServer(MyPolicy).run()`.
  - Schema: `{"row_id": pl.String, "reward": pl.Float32}` — one row per scenario (`<building>/<weather>`), holding the episode mean of `r_t`.
  - Leaderboard metric: `MAE(0.0, reward)` across all 30 scenarios (lower is better; `0.0` is ideal).
- **Runtime budget**:
  - 30 scenarios × 8,640 steps = **259,200 steps** total, within **≤ 9 hours** offline Kaggle Notebook runtime (`~125 ms/step` total budget including simulator step; policy inference should stay well below `~10 ms/step`).

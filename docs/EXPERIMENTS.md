# Experiments

All local numbers are the competition metric: mean over scenarios of the
absolute mean per-step reward (lower is better). Full credit only at 8,640
steps per scenario. Short runs are marked and are for direction only.

## Reference points

| source | number |
|---|---|
| Leaderboard rank 1 (susuky) | 0.00837 |
| Leaderboard rank 10 (top-10 edge, 2026-12-12) | 0.00859 |
| Owner best submission (`Model-inversion policy`, 2026-12-09) | 0.01091 (rank 769) |
| Owner kernel `smart-buildings-occupancy-v2` v1 (`Occupancy v2`) | 0.12584 |
| Owner `PID baseline v1` (2026-12-07) | 0.10976 |
| Shipped baselines on the 30 training scenarios | pid_water 0.0297, pid 0.0311, fixed_setpoint 0.0349, bang_bang 0.0951 |

### E9: night-gas change, one knob at a time

Idea: the morning recovery may start too early, so the building sits warm all
night and loses heat. `start_lead_max` is the look-ahead the base policy allows
before it starts heating (36 h in the original). Four values were run at 8,640
steps on the same scenarios:

| policy | start_lead_max | fairbanks_1 score | fairbanks_1 energy | 0601/fairbanks_3 | 0601/phoenix_7 |
|---|---|---|---|---|---|
| mi | 432 (36 h) | 0.04705 | 538 | 0.01513 | 0.00430 |
| mi_lead144 | 144 (12 h) | 0.04705 | 538 | | |
| mi_lead96 | 96 (8 h) | 0.04705 | 538 | 0.01513 | 0.00430 |

Every value gives a bit-identical result. The look-ahead is not the limit: the
policy's `_start_pressure` rule already starts the recovery only when the model
says the comfort band cannot be reached in the remaining steps, and that moment
is under 8 hours before occupancy on every scenario tested. So the night gas in
fairbanks is not slack in the schedule, it is the heat needed to be at 294 K by
06:00 at -40 C. Cutting it means missing the band, which costs 0.6 weight
comfort, not 0.2 weight gas.

Follow-up: `mi_sc100` and `mi_sc115` trust 100% / 115% of the plant capacity
instead of 75%, so the start rule waits longer. Same fixed scenario, same
steps, same weather:

| policy | start_capacity | fairbanks_1 score | fairbanks_1 energy |
|---|---|---|---|
| mi | 0.75 | **0.04705** | 538 |
| mi_sc100 | 1.00 | 0.04715 (+0.2%) | 535 |
| mi_sc115 | 1.15 | 0.04729 (+0.5%) | 534 |

Both are worse. The energy saved (3 and 4 units of 538) is smaller than the
comfort lost when the start is late. **The night-gas idea is closed**: the
policy never carries unused night heat, and every attempt to shorten the
recovery loses more comfort than it saves gas. No further runs on it.

Lesson for the next change: in fairbanks the gas is the heat the building
really needs to reach 294 K by 06:00, so the only way down is to need less heat
(fewer heated air changes), not to start later.

## Runs

| # | policy | scenarios | steps | score | note |
|---|---|---|---|---|---|
| E1 | balance (v0, no night floor) | building_train_1/atlanta_2 | 576 | 0.0833 | smoke; motion works, comfort bad in the morning |
| E2 | balance (v1, 1 K night floor) | building_train_1/atlanta_2 | 864 | 0.1418 | night floor costs far more gas than it saves |
| E3 | night2 (2 K night floor) | building_train_1/atlanta_2 | 864 | 0.0764 | wider floor is better, still worse than floating |
| E4 | float (no night floor, no preheat) | building_train_1/atlanta_2 | 864 | 0.0495 | best of the four; energy dominates |

Open question at this point: the shipped `fixed_setpoint` scores 0.0262 on
atlanta_2, so a rule-based policy that floats at night is still far behind a
policy that just holds the band. Measuring where the loss sits (comfort vs
energy) for `fixed_setpoint`, `pid_water` and `float` on a full episode.

### E5: where the loss sits, full episode, building_train_1/atlanta_2

| policy | score | comfort (weighted) | energy (weighted) | carbon (weighted) |
|---|---|---|---|---|
| fixed_setpoint | 0.02561 | -0.00713 | 0.00224 | 0.00199 |
| pid_water | 0.02458 | -0.00688 | 0.00216 | 0.00177 |
| float (mine) | 0.04405 | -0.00723 | 0.01211 | 0.01025 |

Comfort is about 83% of the loss for the good baselines. My float policy gets
exactly the same comfort as `fixed_setpoint` and spends 5x the energy, so the
night setback bought nothing and cost a lot: the recovery heat is expensive
because it is applied wide open to every zone. Rule-based tuning has to fix
energy efficiency, not the schedule idea.

### E6: three-day comparison, three climates (864 steps, not comparable to 8640)

| policy | fairbanks_1 | phoenix_6 | singapore_7 | mean |
|---|---|---|---|---|
| pid_water | 0.0868 | 0.0927 | 0.1482 | 0.1092 |
| smart (mine) | 0.2892 | 0.2921 | 0.1783 | 0.2532 |
| float (mine) | 0.2409 | 0.2022 | 0.1655 | 0.2029 |

My rule-based line is 2x worse than `pid_water` even at three days. A rule-based
controller would have to be much better than `pid_water` (0.0297 over the 30
scenarios) before it could threaten the 0.01091 to beat, and it is not close.
So the working line is the owner's model-based policy.

### E7: owner's model-inversion policy, local, 6 hard scenarios (8640 steps)

Scenario set and the shipped baselines on the same scenarios (from
`baseline_returns.json`, same metric):

| scenario | bang_bang | fixed_setpoint | pid | pid_water | mi |
|---|---|---|---|---|---|
| building_train_1/fairbanks_1 | 0.28711 | 0.14749 | 0.15128 | 0.21168 | **0.04705** |
| building_train_2/phoenix_6 | 0.29353 | 0.16599 | 0.10527 | 0.07083 | |
| building_train_4/atlanta_5 | 0.24998 | 0.02744 | 0.02884 | 0.02848 | **0.00681** |
| building_train_5/singapore_4 | 0.30261 | 0.02384 | 0.18554 | 0.10852 | |
| building_train_7/denver_5 | 0.24476 | 0.13896 | 0.04304 | 0.03609 | |
| building_train_8/phoenix_4 | 0.30776 | 0.19971 | 0.18580 | 0.15801 | |
| mean of the 6 | 0.28096 | 0.11724 | 0.11663 | 0.10227 | |

This subset is much harder than the 30-scenario average (pid_water 0.102 here
against 0.0297 there), so its mean cannot be read as the leaderboard number.

Finished before the sweep was stopped (the PC was shared with the owner's own
training job at the time, so a 30-day episode took 12-25 minutes):

| scenario | pid_water | mi |
|---|---|---|
| building_train_1/fairbanks_1 | 0.21168 | 0.04705 |
| building_train_2/phoenix_6 | 0.07083 | 0.00852 |
| building_train_4/atlanta_5 | 0.02848 | 0.00681 |

### E8: held-out set (the number that predicts the hidden score)

Built from the generator, not from anything any tuning used.

* Buildings: seeds 601, 603, 604 (`run_floor_generator`), 4/4/3 floors,
  5/5/6 AHUs, 35-45 zones, own envelope materials.
* Weather: strips that no shipped scenario uses: fairbanks_3, phoenix_7,
  singapore_5, denver_4, atlanta_4, atlanta_7.
* Pairing: 0601+fairbanks_3, 0601+phoenix_7, 0603+singapore_5, 0603+denver_4,
  0604+atlanta_4, 0604+atlanta_7. Six scenarios, 8,640 steps each.

Generated into `starter-kit/smart_buildings/heldout_v2`.

Two traps found while building it, both now documented in RUNBOOK:

1. The generator's default footprint (636x434) gives a 1.1M-cell solver grid,
   five times a shipped building. Five workers then run the 16 GB machine out
   of memory mid-episode. The YAML footprints were cut to the shipped range
   (350-370 x 185-200), which gives 35-45 zones and 0.12-0.14 s per step.
2. The generator writes Windows backslashes into `config.gin`, and gin reads
   `\b` and `\f` as escape characters, so the scenario fails to load. Rewrite
   the six config files with forward slashes after generating.

What the two finished scenarios say:

* `mi` is 4-4.5x better than the best shipped baseline on both, and its atlanta
  number (0.00681) is already below the 0.00859 top-10 line, so the family is
  competitive where the climate is mild.
* Its cold-weather number is 7x its mild-weather number: 0.04705 on fairbanks_1,
  of which energy is 538 normalized units and comfort only 56. Unused setback is
  the first thing to test there: MI holds the band all night, and every one of
  those night steps is gas.

Six-scenario held-out result (all finished, `out/log_holdoutA.txt`):

| scenario | climate | score | comfort | energy | carbon |
|---|---|---|---|---|---|
| building_0601/fairbanks_3 | cold | 0.01513 | 19% | 21% | 59% |
| building_0601/phoenix_7 | hot-dry | 0.00430 | 8% | 74% | 19% |
| building_0603/denver_4 | mixed cold | 0.00532 | 8% | 55% | 36% |
| building_0603/singapore_5 | hot-humid | 0.01159 | 5% | 77% | 18% |
| building_0604/atlanta_4 | mixed | 0.00663 | 5% | 76% | 19% |
| building_0604/atlanta_7 | mixed | 0.00297 | 5% | 72% | 23% |
| **mean** | | **0.00766** | | | |

`mi_lead96` gives the same mean to five decimals on all six, which confirms E9.

Held-out mean 0.00766 against the public 0.01091 is a transfer loss of 30%
(0.00766 -> 0.01091), close to the 34% seen on the 30 shipped scenarios.
At that loss, a held-out 0.0064 is needed to reach 0.00859.

### E10: which term carries the score

The three reward terms, as a share of every scenario's total (weighted values):

| scenario | comfort | electricity+gas cost | carbon |
|---|---|---|---|
| cold (fairbanks_1, 39 zones) | 9% | 26% | 65% |
| cold (0601/fairbanks_3) | 19% | 21% | 59% |
| denver_4 | 8% | 55% | 36% |
| hot (singapore_5, atlanta_4, atlanta_7, phoenix_7) | 5-8% | 72-77% | 18-23% |

The competition set is 6 fairbanks, 6 denver, 6 phoenix, 6 atlanta, 6 singapore:
12 cold and 18 warm scenarios. So the largest single cost over the whole
leaderboard is **electricity in warm weather**, and the second is **gas in cold
weather**, both of them carried by the air and water plant, not by comfort.

### E11: device split and hour profile (`scripts/diag_terms.py`)

A 6-day window (1,728 steps, the same steps as the metric) with the RewardInfo
the environment already builds, so the run is bit-identical to a normal one:

| scenario | blower | chiller | pump | gas | comfort |
|---|---|---|---|---|---|
| building_train_1/fairbanks_1 | 2.0 kW (7%) | 0 | 0.6 kW (2%) | **163 kW (91%)** | 0.003 |
| building_0603/singapore_5 | 1.6 kW (6%) | **22.8 kW (93%)** | 0 | 0.4 kW | 0.000 |
| building_0604/atlanta_4 | 0.9 kW (7%) | **11.1 kW (92%)** | 0 | 0.5 kW | 0.000 |

By hour, the shape of each climate:

* **Cold (fairbanks_1).** Gas is 65 W at night (tank standing loss only), 517 kW
  in the 06:00 recovery hour, then falls 421 -> 207 kW through the day. The
  morning hour is the peak of the whole episode, and the comfort shortfall is
  also at its peak there (0.155, 0.082, 0.052 at 06, 07, 08). So the recovery
  arrives late rather than early: the plant cannot lift 39 zones to 294 K at
  -40 C any faster, which is why E9 found no slack to cut.
* **Warm (singapore_5, atlanta_4).** The chiller runs only while the building
  is occupied, holds 38-45 kW flat in Singapore (14-23 kW in Atlanta), and the
  comfort shortfall is 0.000 for every occupied hour except 06:00 (0.031 in
  Singapore, while it pulls down).
* The implied cooling per zone in Singapore is 22.8 kW x 3.5 / 45 = 1.8 kW,
  which is the building's own 10 W/m2 internal gain on a 150-180 m2 zone. The
  chiller is charging for the load, not for waste.

The electricity price is a time-of-use schedule that is public in the kit:
18 c/kWh 06:00-11:59, 20 c/kWh 12:00-18:59 weekdays, 16 c/kWh otherwise and all
weekend. Gas has no hourly price (monthly only).

### E12: price-aware cooling target (`mi_ps`) -- rejected

Idea: the base policy always aims at the warm edge of the comfort band, so it
buys every kilowatt-hour at the price of the clock. `mi_ps` aims at the cold
edge before noon (cheap) and lets the building drift back to the warm edge
through the 20 c afternoon. One knob, `shift_k = 2.4 K` (the band is 2.46 K),
no other change.

Same buildings, same weather, same 1,728 steps as the E11 window above:

| scenario | policy | score | energy total | carbon total | comfort total |
|---|---|---|---|---|---|
| building_0603/singapore_5 | `mi` | 0.01214 | 80.5 | 19.1 | -1.8 |
| building_0603/singapore_5 | `mi_ps` | 0.01477 | 97.5 (+21%) | 22.9 (+20%) | -2.4 |
| building_0604/atlanta_4 | `mi` | 0.00581 | 39.5 | 9.8 | -0.3 |
| building_0604/atlanta_4 | `mi_ps` | 0.00663 | 45.1 (+14%) | 11.0 | -0.4 |
| mean of the two | `mi` | **0.00897** | | | |
| mean of the two | `mi_ps` | 0.01070 (+19%) | | | |

Energy rose, it did not fall, and comfort got slightly worse too. Pre-cooling
makes the building colder than the band needs, so it gains more heat from
outside; the 10% price discount on the shifted part does not cover the extra
load. **Rejected.** The base policy already sits at the energy-minimum edge of
the band, so there is no cheaper hour to shift cooling into.

Repair in `scripts/diag_terms.py`: the environment asks for the reward more
than once per step, so before this fix every total in a `diag_terms` run was
doubled. The per-device shares and the hourly shapes were unaffected (same
factor on every component); the absolute normalized sums were not, so only the
kW figures and the shares are used from the runs above. Each simulator step is
now recorded once.

### E13: day 1 against day 6 -- is the loss in the identification start?

Same policy (`mi`), same 1,728 steps, split by simulator day (288 steps each).
The episode starts 2023-01-01 06:00, which is a Sunday, so day 1 holds no
weekday comfort hours. Outside temperature is the mean over each day window.

building_train_1/fairbanks_1 (4 AHUs, 39 zones):

| day | outside | score | gas | chiller | blower | comfort |
|---|---|---|---|---|---|---|
| 1 | -5.5 C | 0.00035 | 1.2 kW | 0 | 0 | 0.0000 |
| 2 | -8.8 C | 0.02365 | 80.7 kW | 0 | 1.0 kW | 0.0004 |
| 3 | -26.8 C | 0.04249 | 126.5 kW | 0 | 1.3 kW | 0.0072 |
| 4 | -33.0 C | 0.06874 | 224.3 kW | 0 | 2.5 kW | 0.0056 |
| 5 | -35.7 C | 0.07646 | 261.0 kW | 0 | 3.3 kW | 0.0027 |
| 6 | -37.4 C | **0.08300** | **283.3 kW** | 0 | 3.7 kW | 0.0028 |

building_0603/singapore_5 (5 AHUs, 45 zones):

| day | outside | score | gas | chiller | blower | comfort |
|---|---|---|---|---|---|---|
| 1 | 25.9 C | 0.00079 | 1.0 kW | 0 | 0 | 0.0006 |
| 2 | 27.0 C | 0.01449 | 0.3 kW | 26.9 kW | 2.5 kW | 0.0007 |
| 3 | 27.1 C | 0.01293 | 0.3 kW | 24.4 kW | 1.6 kW | 0.0007 |
| 4 | 27.8 C | 0.01293 | 0.3 kW | 23.8 kW | 1.6 kW | 0.0010 |
| 5 | 27.9 C | **0.01620** | 0.3 kW | 30.8 kW | 1.9 kW | 0.0008 |
| 6 | 26.5 C | 0.01549 | 0.3 kW | 30.9 kW | 2.0 kW | 0.0000 |

building_0604/atlanta_4 (6 AHUs, 45 zones):

| day | outside | score | gas | chiller | blower | comfort |
|---|---|---|---|---|---|---|
| 1 | 4.3 C | 0.00023 | 1.1 kW | 0 | 0 | 0.0000 |
| 2 | 4.4 C | 0.00626 | 0.3 kW | 12.1 kW | 0.85 kW | 0.0003 |
| 3 | 3.5 C | 0.00791 | 0.3 kW | 15.6 kW | 1.05 kW | 0.0000 |
| 4 | 4.4 C | 0.00729 | 0.3 kW | 14.0 kW | 1.14 kW | 0.0001 |
| 5 | 6.9 C | 0.00638 | 0.3 kW | 11.9 kW | 1.12 kW | 0.0002 |
| 6 | 7.7 C | 0.00676 | 0.3 kW | 13.2 kW | 1.08 kW | 0.0000 |

**Answer: no. Day 1 costs much less than day 6, not more.** Three facts say the
identification start is not a cost:

1. Day 1 is 0.4-1.5% of day 6. Its chiller and blower are exactly zero and gas
   is only the boiler tank loss: the air handlers never ran, because a Sunday
   has no weekday comfort hours.
2. There is no downward trend on the warm buildings either. Singapore runs
   0.0145, 0.0129, 0.0129, 0.0162, 0.0155 over days 2-6 and Atlanta 0.0063,
   0.0079, 0.0073, 0.0064, 0.0068. Both follow the outside temperature, not the
   amount of data the model has seen.
3. Fairbanks rises 3.5x across the six days (1.2 -> 283 kW) while the outside
   falls from -5.5 C to -37.4 C. The rise is a cold snap, and each device term
   tracks it: gas and blower both scale with the load.

So the model reaches its steady behaviour inside the first occupied day, and
changing `P0_DIAG`, `dist_tau` or `slab_tau` has nothing to win. Even if day 1
cost twice day 6 it would be 1 day of 30, at most 3% of the metric.

Where the remaining gap sits, from the same table, day 6 term split:

| scenario | score | comfort | energy cost | carbon | biggest device |
|---|---|---|---|---|---|
| fairbanks_1 | 0.0830 | 3% | 27% | **69%** | gas 91% of energy |
| singapore_5 | 0.0155 | 0% | **81%** | 19% | chiller 93% of energy |
| atlanta_4 | 0.0068 | 0% | **80%** | 20% | chiller 92% of energy |

96-100% of every scenario is the fuel bill for holding the comfort band, and
comfort costs 0-3%. The chiller is charging for the building's own internal
gain; the gas is heating outside air and envelope in a cold snap. There is no
unoccupied slack and no warm-up slack left. The remaining 20% to the top-10 is
therefore the fuel per occupied degree, which the policy cannot move without
either a wider comfort band (comfort is worth 60% of the reward, so that trade
loses) or a change of plant the config fixes: the 30% minimum outside air and
the chiller COP of 3.5 with a 285-305 K supply range.

No change was made in this round. Logged as the reason to stop tuning knobs.

## Controller v2 (new controller, built from the same plant layer)

Plan in `docs/CONTROLLER_V2.md`. The old chat closed three knobs and the
identification start. v2 attacks the only mechanism the history names but never
tested: how far from the comfort band the policy chooses to sit, per zone.

### E14: per-zone learned band inset (`mv2`)

One change against `mi`: the building-wide 0.28 K (heat side) and 0.26 K (cool
side) insets become per zone, learned from each zone's own band error over the
last 6 h while the policy is holding the building. A zone that tracks gets a
0.04 K inset and therefore less fuel; a zone that misses keeps its inset. The
loop is closed on the term comfort is charged for, and a margin may only shrink
from `mi`'s value. Comfort and fuel are both in the row, so the trade is visible.

Same 6 held-out scenarios, both policies in one sweep, 2,880 steps (10 days:
a screen, and not comparable to the 8,640-step numbers above):

| scenario | mi | mv2 | delta | comfort (prod) | energy (eng) |
|---|---|---|---|---|---|
| 0601/fairbanks_3 | 0.01974 | 0.01963 | -0.6% | -18 / -18 | 61 / 61 |
| 0601/phoenix_7 | 0.00611 | 0.00609 | -0.3% | -3 / -3 | 64 / 64 |
| 0603/denver_4 | 0.00614 | 0.00605 | **-1.5%** | -4 / -4 | 26 / 25 |
| 0603/singapore_5 | 0.01109 | 0.01109 | 0.0% | -3 / -3 | 122 / 122 |
| 0604/atlanta_4 | 0.00533 | 0.00534 | +0.2% | -1 / -1 | 59 / 59 |
| 0604/atlanta_7 | 0.00416 | 0.00412 | -1.0% | 0 / -1 | 47 / 46 |
| **mean** | **0.00876** | **0.00872** | **-0.5%** | | |
| building_train_1/fairbanks_1 | 0.05435 | 0.05446 | +0.2% | -29 / -29 | 199 / 199 |

Comfort is unchanged on every scenario, which is what the closed loop is
supposed to guarantee. The score moves by 0.5% at best.

Why it is small, measured (`scripts/probe_margins.py`, 576 steps, prints the
final per-zone insets and the band error they were learned from):

| scenario | heat side | cool side | verdict |
|---|---|---|---|
| 0603/singapore_5, 45 zones | all at the 0.04 K floor | **all at the 0.26 K cap**, mean band error 0.82 K above the high edge | the box cannot reach the target during the pull-down, so there is no margin to give back |
| 0603/denver_4, 45 zones | 41 of 45 at the 0.28 K cap, mean error 2.49 K below the low edge | all at the 0.04 K floor | heating-limited, so the heat side has nothing to give; the whole -1.5% is the cool side |

So the inset is only worth its 0.22 K on the side where the plant has headroom,
and where the plant has headroom the zone load does not depend on 0.22 K of
target: in Singapore the chiller energy is identical to the unit (122 both
policies) because the cooling delivered is the zone gain, not a function of the
setpoint. **The band-edge lever is real but worth about 0.5%, not the 20% that
is needed.** It is kept in the source because it costs nothing and it is a
strictly safer base for the next round.

### E15: the recovery starts earlier (`mv2_early`)

The margin probe found the one term with real money in it: on a mixed-cold
held-out building the zones sit about 2.5 K below the low edge through the
holding window, and E11 measured the same thing on fairbanks_1 (peak shortfall
0.155 K at 06:00). E9 tested `start_capacity` at 1.0 and 1.15, which start the
recovery *later*, and both lost. The other direction was never run.

One knob: `start_capacity` 0.75 -> 0.5 on top of `mv2`. The start rule then
believes it has half the plant capacity, so it fires earlier.

Same 3 held-out scenarios, all 3 policies in one sweep, 2,880 steps. `mv2` is in
the row so the recovery change is separated from round 1's margin change:

| scenario | mi | mv2 | mv2_early | delta vs mi | comfort (prod) mi/mv2/early | energy (eng) mi/mv2/early |
|---|---|---|---|---|---|---|
| 0601/fairbanks_3 | 0.01974 | 0.01963 | **0.01872** | **-5.2%** | -18 / -18 / **-12** | 61 / 61 / 62 |
| 0603/denver_4 | 0.00614 | 0.00605 | 0.00605 | -1.5% | -4 / -4 / **-3** | 26 / 25 / 26 |
| 0601/phoenix_7 | 0.00611 | 0.00609 | 0.00609 | -0.3% | -3 / -3 / -3 | 64 / 64 / 64 |
| **mean of 3** | **0.01066** | 0.01059 | **0.01029** | **-3.5%** | | |

This is the first change in the whole history that moves the score by more than
noise. It works exactly where the probe said it would: on the cold held-out
building the comfort regret falls by a third (-18 -> -12) for one unit of extra
energy (61 -> 62). In phoenix there is no night heating demand, so the change is
inert, bit-identical to `mv2`. In denver the comfort regret improves (-4 -> -3)
and the energy rises by the same amount, so the net is the round-1 margin gain.

Why the earlier start pays here but lost in E9: E9 moved the start *later* on a
scenario where gas is 91% of the energy (fairbanks_1 at -40 C), so extra warm
night hours cost more than the comfort they bought. It never tested the other
direction, and it never tested a scenario where the recovery misses the band by
2.5 K. On a new building in a moderately cold climate that is where the money
is: the plant is at its limit at 06:00, so the only way to reach the band is to
begin sooner.

Arithmetic of the gain on fairbanks_3: comfort term 0.6 x 6 = 3.6 units better,
energy 0.2 x 1 = 0.2 worse, carbon also slightly worse; net about 3.0 units of
56 over 2,880 steps, which is the -0.00102 in the score.

`building_train_1/fairbanks_1`, the arctic case where E9 said gas rules, same
2,880 steps, one sweep:

| policy | score | comfort (prod) | energy (eng) | delta vs mi |
|---|---|---|---|---|
| mi | 0.05435 | -29 | 199 | |
| mv2 | 0.05446 | -30 | 199 | +0.2% |
| mv2_early | **0.05390** | -28 | 200 | **-0.8%** |

So even at -40 C the earlier start pays: one unit of gas buys one unit of
comfort and the comfort weight (0.6) is three times the energy weight (0.2).

Full 6-scenario held-out screen with the new controller, 2,880 steps, combined
from `out/r2_held`, `out/r1_held` (the three unchanged scenarios, where the
change is bit-inert) and `out/r2_rest`:

| scenario | mi | mv2_early | delta |
|---|---|---|---|
| 0601/fairbanks_3 | 0.01974 | 0.01872 | -5.2% |
| 0603/singapore_5 | 0.01109 | 0.01109 | 0.0% |
| 0601/phoenix_7 | 0.00611 | 0.00609 | -0.3% |
| 0603/denver_4 | 0.00614 | 0.00605 | -1.5% |
| 0604/atlanta_4 | 0.00533 | 0.00534 | +0.2% |
| 0604/atlanta_7 | 0.00416 | 0.00412 | -1.0% |
| **mean** | **0.00876** | **0.00857** | **-2.2%** |

Comfort over the 6: prod -29,-3,-4,-3,-1,0 (mi) against -28,-3,-3,-3,-1,-1
(early). Unchanged to the unit apart from the two cold scenarios, where it
improves.

**Not comparable to 0.00766.** These are 10-day screens, not the 30-day metric,
and the 6-day window in E11-E13 is cheaper than the later cold snap. The full
8,640-step mean for `mv2_early` is the next thing to measure; until it exists,
0.00766 stays the verified full-length number for `mi`.

### E16: `mv2_early` at full length — the 10-day gain held at 30 days

No change was made in this round. It exists to turn E15's screen into a number
that can be compared with `mi`'s verified 0.00766. `mv2_early` at 8,640 steps,
same buildings, same weathers, same worker count:

| scenario | mi (8,640) | mv2_early (8,640) | delta | prod | eng | carbon |
|---|---|---|---|---|---|---|
| 0601/fairbanks_3 | 0.01513 | **0.01437** | **-5.0%** | -29.1 | 142 | 391 |
| 0603/singapore_5 | 0.01159 | 0.01159 | 0.0% | -8.7 | 384 | 388 |
| 0604/atlanta_4 | 0.00663 | 0.00663 | 0.0% | -4.7 | 218 | 397 |
| 0603/denver_4 | 0.00532 | **0.00523** | -1.7% | -6.6 | 122 | 373 |
| 0601/phoenix_7 | 0.00430 | **0.00429** | -0.2% | -4.7 | 136 | 298 |
| 0604/atlanta_7 | 0.00297 | **0.00292** | -1.7% | -2.0 | 90 | 220 |
| **6 mean** | **0.00766** | **0.00751** | **-2.0%** | | | |
| train_1/fairbanks_1 | 0.04705 | **0.04678** | -0.6% | -48 | 542 | |

Wall time 2,311 s for the 6 held-out and 1,079 s for fairbanks_1, `ok=6/6` and
`ok=1/1`. Trees: `out/r3_held_full`, `out/r3_train_full`.

The short-run gain was -2.2%; at 30 days it is -2.0%. It held. The pattern is
also the same: the gain is on the scenario whose morning recovery is short of
the band (fairbanks_3, -5.0%, where the comfort regret falls from -31 to -29 for
+4 units of gas), it is smaller on the arctic building where gas is 91% of the
cost (-0.6%), and it is exactly zero on the two scenarios where the plant
reaches the band on time (singapore_5, atlanta_4: bit-identical energy and
comfort).

What that says about the mechanism: `start_capacity` only matters in the window
where the start rule is deciding, and only when the plant cannot close the
deficit after occupancy begins. Everywhere else the change is inert by
construction, so the remaining -2.0% cannot be grown by moving the same knob
unless the deficit is still open. Round 3 (`start_capacity` 0.35) tests exactly
that.

Not comparable with the public 0.01091: that came from a 30-scenario local mean
of 0.00815, and these 6 scenarios are not the same 30.

### E17: round 3, `start_capacity` 0.5 -> 0.35 (screen) — the knob is spent

One change, the same knob E15 found, moved one step further, on top of E15's
controller. Prediction from E16 was that it gains only if the morning deficit is
still open.

| scenario | mi | mv2_early (0.5) | mv2_c3 (0.35) | vs early | prod early/c3 | eng early/c3 |
|---|---|---|---|---|---|---|
| 0601/fairbanks_3 | 0.01974 | 0.01872 | **0.01854** | -1.0% | -12 / -10 | 62 / 63 |
| 0603/singapore_5 | 0.01109 | 0.01109 | 0.01109 | 0.0% | -3 / -3 | 122 / 122 |
| 0601/phoenix_7 | 0.00611 | 0.00609 | 0.00609 | 0.0% | -3 / -3 | 64 / 64 |
| 0603/denver_4 | 0.00614 | 0.00605 | 0.00618 | **+2.1%** | -3 / -3 | 26 / 27 |
| 0604/atlanta_4 | 0.00533 | 0.00534 | 0.00534 | 0.0% | -1 / -1 | 59 / 59 |
| 0604/atlanta_7 | 0.00416 | 0.00412 | 0.00412 | 0.0% | -1 / -1 | 46 / 46 |
| **mean** | **0.00876** | **0.00857** | **0.00856** | **-0.1%** | | |

2,880 steps, 6 held-out scenarios, one policy, `out/r4_held_scr`, `ok=6/6`,
wall 901 s.

The change is now trading instead of gaining. On fairbanks_3 the comfort regret
betters again (-12 -> -10) for one unit of gas (62 -> 63), which is the same
trade that paid in E15, but it is now small: 1.6 units of score out of 56. On
denver_4 the extra night gas buys no comfort at all (prod -3 both ways, energy
26 -> 27), so it loses 2.1%. The other four scenarios are bit-identical, because
there is no night heating demand and the start rule never fires.

Reading: the recovery on the cold held-out building is now early enough. Going
further only heats the building through hours that were already fine. The
mechanism has one free parameter and it is at its optimum between 0.5 and 0.35,
so this is the end of the line for `start_capacity`.

**Stop-rule status: round 3 gained 0.1%, which is the first of the two rounds
below 1% that stop this line.** Round 4 must gain 2% or more to keep the line
alive; if it also lands under 1%, the line stops by the owner's rule. The
8,640-step confirmation of round 3 (`out/r4_held_full`, `out/r4_train_full`) was
already running when this result arrived.

### E18: round 3 at full length — flat, and the controller line stops

No change: `mv2_c3` (`start_capacity` 0.35) at 8,640 steps on the same 6
held-out scenarios, against the E16 numbers for `mv2_early` and the old `mi`
references.

| scenario | mi (8,640) | mv2_early (0.5) | mv2_c3 (0.35) | vs early | prod early/c3 | eng early/c3 |
|---|---|---|---|---|---|---|
| 0601/fairbanks_3 | 0.01513 | 0.01437 | **0.01426** | -0.8% | -29.1 / -23.8 | 142 / 146 |
| 0603/singapore_5 | 0.01159 | 0.01159 | 0.01159 | 0.0% | -8.7 / -8.7 | 384 / 384 |
| 0604/atlanta_4 | 0.00663 | 0.00663 | 0.00663 | 0.0% | -4.7 / -4.7 | 218 / 218 |
| 0603/denver_4 | 0.00532 | **0.00523** | 0.00527 | **+0.8%** | -6.6 / -6.6 | 122 / 123 |
| 0601/phoenix_7 | 0.00430 | 0.00429 | 0.00429 | 0.0% | -4.7 / -4.7 | 136 / 136 |
| 0604/atlanta_7 | 0.00297 | **0.00292** | **0.00289** | -1.0% | -2.0 / -2.0 | 90 / 90 |
| **6 mean** | **0.00766** | **0.00751** | **0.00749** | **-0.27%** | | |

`out/r4_held_full`, 6/6 ok, wall 2,600 s. The arctic case at 8,640 steps
(`out/r4_train_full`) was still running when this was written; its 2,880-step
screen was 0.05330 against 0.05390 for `mv2_early` and 0.05435 for `mi`.

The shape is now clear and it is the same at 10 and at 30 days: the earlier
start converts gas into comfort on the cold deficit (fairbanks_3, comfort regret
-29.1 -> -23.8 for +4 units of gas) and pays gas for nothing where the plant is
not short (denver_4, +1 unit of gas, comfort unchanged). The net is -0.27%.

**Stop-line decision.** Round 1 gained 0.5%. Round 2 gained 2.0%. Round 3
gained 0.27%, which is under 1%: it is the first of the two rounds in a row that
the stop rule needs, and it is far below the 2% that would justify one more
single change. So **the controller line stops at `mv2_early`, 0.00751**, and the
next work is transfer loss, not another knob. The mechanism is understood: the
remaining fuel is the load of the building, not slack in the schedule, and the
one schedule parameter that had slack is now at its optimum between 0.35 and
0.5. The arctic case at full length came in at 0.04622 against 0.04678 for
`mv2_early` and 0.04705 for `mi` (-1.2% against `mv2_early`), `ok=1/1`, wall
1,101 s, `out/r4_train_full`.

### E19: the tail stress set — the score is violent at the edges

Question: the owner's notebook scored 0.00815 on the 30 shipped scenarios and
0.01091 public, a factor of 1.339. Is the gap caused by the hidden set
containing scenarios at the edge of the range, where the score is much worse?

Method: I ranked all 48 shipped weather strips by the mean outdoor temperature
of their own 30-day window (`scripts/weather_rank.py`), so the extremes are
measured, not guessed. The coldest is `fairbanks_1` (mean -21.4 C, min -42.0 C);
the hottest dry strip is `phoenix_5` (mean 36.8 C, max 46.1 C); the hottest humid
one is `singapore_4` (mean 28.7 C at 23 C dew point). I paired all three with
`building_0603`, the largest footprint inside the 350-370 by 185-200 limit
(370x200, 4 floors, 42 zones), and ran `mi` at 8,640 steps.

The generator wrote backslashes into `config.gin`, and gin reads a backslash as
an escape: the first run died in 5 s with `OSError: [Errno 22]` on `\x08uilding`.
`scripts/fix_gin_paths.py` rewrites them to forward slashes; the second run was
clean, `ok=3/3`, wall 2,038 s.

| scenario | weather mean / max | mi score | comfort | energy | against 0.00815 |
|---|---|---|---|---|---|
| 0603/fairbanks_1 | -21.4 / 1.1 C | **0.11331** | -451 | 1059 | **13.9x** |
| 0603/phoenix_5 | 36.8 / 46.1 C | **0.02533** | -29 | 818 | 3.1x |
| 0603/singapore_4 | 28.7 / 33.7 C | **0.01189** | -8 | 396 | 1.5x |
| **mean of 3** | | **0.05018** | | | **6.2x** |

**Answer: no, the mean does not land at 1.34 times. It lands at 6.2 times, five
times higher than the gap.** So the hidden set is not made of these extremes;
if it were, the public score would be near 0.05, not 0.011.

What the run does establish, and it is the useful part:

* One extra extreme scenario is enough. On a 30-scenario mean at 0.00815, one
  scenario at 0.11331 adds +0.0035, which is +43% and would overshoot the 34%
  gap by itself. One `phoenix_5`-class scenario adds +7%. So two or three hard
  scenarios in the hidden 30 reproduce 1.34 exactly. The tail is a *sufficient*
  cause; this run cannot show it is the actual one.
* The cold extreme is not a control failure, it is a plant-limit failure:
  comfort -451 with energy 1059 on 42 zones means the heating plant cannot hold
the band at -42 C in this building. No controller avoids that cost. If the
  hidden set holds such a scenario, it is a fixed charge, not something to tune.
* The score is far more sensitive to the weather than to the building: the same
  building_0603 scores 0.0053 on `denver_4` and 0.1133 on `fairbanks_1`, a factor
  of 21. That is why a small change in the mix of the hidden set moves the mean
  so much, and why the 30 shipped scenarios may not bound it.
* The shipped 30 already contain both extremes (`fairbanks_1` at 0.04705 and
  `phoenix_5` on building_train_1), so "the hidden set has one cold scenario"
  cannot be the whole story: the training mean already carries that charge. The
  hidden set must have *more* such scenarios, or weather outside the shipped
  CSVs, or buildings outside the 12 shipped definitions.

The three remaining untested axes inside the kit are the building definitions
`building_0500`, `building_0501` and `building_0502`, which appear in no shipped
scenario and in no held-out scenario. Their envelope parameters are unknown, and
E19 shows the envelope and the climate, not the controller, set the score. That
is the next test.

### E20: the three unused building definitions — unseen building is not the gap

Question: is the local-to-public gap (0.00815 local, 0.01091 public, factor
1.339) caused by building identity, that is, by the hidden set containing
buildings whose envelope is harder than the 12 shipped definitions?

Envelope of the three, from `scripts/buildings_table.py`. There is no separate
window-area field in a building YAML: the glazing share is blended into
`exterior_cv_conductivity`, and the generator documents `1/U = 0.1/k + 0.299`,
so the facade U below is the number that decides the conduction load.

| building | footprint | floors | AHUs | room size | occ/zone | facade U | vs named buildings |
|---|---|---|---|---|---|---|---|
| building_0500 | 360x190 | 4 | 4 | 33-45 | 1 | 1.38 | inside 1.17-2.08 |
| building_0501 | 350x215 | 3 | 5 | 36-50 | 1 | 1.16 | tightest in the kit |
| building_0502 | 375x185 | 2 | 4 | 39-53 | 2 | 1.73 | inside 1.17-2.08 |
| building_0603 (held-out) | 370x200 | 4 | 3 | 40-55 | 1 | 2.04 | leaky |
| building_train_7 | 325x218 | 2 | 4 | 25-36 | 1 | 2.08 | leakiest |

All three sit inside the envelope range of the named buildings (U 1.17 for 0604
to 2.08 for train_7; footprints 318-430 by 185-301; 2-4 floors). None is an
outlier, so the prior was that they score like ordinary buildings.

`building_0500` cannot be generated at all. The kit's own guard rejects seed
500: two zones come out below the 20 m2 minimum (12.48 and 18.00 m2) and the
generator stops with `ValueError: ... change the seed and measure again`. So a
hidden scenario of that definition cannot exist through this generator either.
That leaves two buildings.

Run: 0501 and 0502 on `denver_4`, the same strip `building_0603` uses in the
held-out set, so the building is the only difference. 8,640 steps, `mi` and
`mv2_early` in one sweep, `out/unseen_v1`, `ok=4/4`, wall 1,565 s.

| scenario | mi | mv2_early | comfort | energy | mi against 0.00815 | mi against 0.00766 |
|---|---|---|---|---|---|---|
| 0501/denver_4 | **0.00277** | 0.00275 | -1 | 84 | 34% | 36% |
| 0502/denver_4 | **0.00293** | 0.00289 | -4 | 78 | 36% | 38% |
| **mean** | **0.00285** | **0.00282** | | | **35%** | **37%** |
| 0603/denver_4 (reference) | 0.00532 | 0.00523 | -7 | 122 | 65% | 69% |

**Answer: no.** The two unseen buildings score 0.00285, which is 35% of the 30
scenario mean and 37% of the held-out mean, and 54% of `0603/denver_4` on the
identical weather. An unseen building makes a scenario cheaper, not dearer.
Their envelopes are ordinary and their zone counts are small (2-3 floors, 4-5
AHUs), so they carry less plant and less fuel. The controller transfers without
loss: `mv2_early` is 0.7% and 1.4% better on the two, the same trade as on the
held-out set.

So building identity is ruled out as the cause of the 1.339 factor. Of the
remaining causes, one is measured and sufficient (a harder mix of weather: one
extreme scenario in 30 is +43%, E19), and one is not measured at all: whether
his local 0.00815 was produced on the same footing as the leaderboard. The next
test is the paired harder-mix test: 3 shipped buildings, each on its shipped
strip and on a harder strip chosen by measured severity, 6 runs at 8,640 steps
(about 40 min, 2 batches). If the harder-mix mean is about 1.34 times the
shipped-strip mean, the gap is the mix of the hidden set and no policy change
touches it. If it is about 1.0, the mix is not the cause and the measurement
path is what remains.

### E21: the paired harder-mix test — the mix is the cause, and it is not the weather alone

Same three buildings, run twice: once on the strip the 30 shipped scenarios give
them, once on a harder strip chosen by measured severity (E19's ranking), not by
name. `mi`, 8,640 steps, one sweep, `out/mix_v1`, `ok=6/6`, wall 2,105 s.

| building | shipped strip (mean T, severity) | score | harder strip (mean T, severity) | score | per-pair ratio |
|---|---|---|---|---|---|
| building_train_8 | denver_6 (22.1 C, sev 1.1) | 0.00340 | fairbanks_1 (-21.4 C, sev 42.4) | **0.04244** | **12.5x** |
| building_train_7 | denver_5 (24.2 C, sev 3.2) | 0.00450 | singapore_2 (28.3 C, sev 7.3) | **0.00613** | **1.36x** |
| building_train_4 | denver_2 (5.0 C, sev 16.0) | 0.00562 | phoenix_5 (36.8 C, sev 15.8) | **0.01309** | **2.33x** |
| **mean** | | **0.00451** | | **0.02055** | **4.56x** |

Severity here is `|mean outdoor T - 21 C|`, the distance from the no-load point.

**Ratio is 4.56x, not 1.34x and not 1.0x.** The mix is therefore not innocent and
not merely sufficient: it is far more potent than the gap needs. The per-pair
range straddles the gap from below and above, 1.36x to 12.5x, so a hidden 30 that
is only *slightly* harder than the shipped 30 reproduces 1.34 exactly. The
smallest pair does it on its own: `building_train_7` on `singapore_2` costs 36%
more than the same building on its shipped strip.

What the numbers say about the mechanism, in order of size:

* It is the **pairing**, not the building and not the weather. Every building in
  this test is a shipped definition and every strip is shipped, but a strip the
  shipped set does not give that building is worth 1.4x to 12.5x. The shipped 30
  pair each building with one strip per station; the hidden 30 is a fresh
  pairing of new buildings with new strips, so it can pair a leaky building with
  a cold window. E19 measured what that costs: `building_0603` (U 2.04) on its
  shipped `denver_4` is 0.00532, the same building on `fairbanks_1` is 0.11331.
* **Direction matters more than |delta T|.** `building_train_4` at 5.0 C (sev
  16.0) and at 36.8 C (sev 15.8) are the same distance from the no-load point,
  and the hot side costs 2.33x more (0.00562 against 0.01309, energy 59 against
  418). So a hidden set with more hot pairings is dearer than one with more cold
  ones at equal severity.
* Arithmetic for the public score: one bad pairing adds (0.04244 - 0.00815) / 30
  = +0.0011 to a 30-scenario mean, which is +14%. Two bad pairings are +28%, and
  a mix of one cold and one hot unlucky pairing crosses the 34% gap. Nothing
  extra is needed.

### E22: is his local 0.00815 on the same footing as the leaderboard? Yes

Checked against `starter-kit/score_leaderboard.py`, `starter-kit/README.md`,
`docs/COMPETITION.md` and `src/run_eval.py`:

| item | leaderboard | local | match |
|---|---|---|---|
| formula | mean over scenarios of `|total_reward_i / 8640|` | `avg_reward = total / n`, score = mean of abs | yes |
| weighting | flat, equal weight, no grouping | same | yes |
| scenario count | 6 buildings x 5 strips = 30 | 30 shipped, same structure | yes |
| steps | 8,640 (30 days), no warm-up, every step scored | 8,640 default | yes |
| other lengths | scoring refused outright | run_eval also scales with steps | yes |
| seeds | deterministic, each pair run once | same config files | yes |

So there is no measurement artifact: `score_leaderboard.py` even refuses a
results tree that was run at another step count. His 0.00815 is an honest local
number on the same ruler, and the honest comparison is 0.00815 local against
0.01091 public. The best controller in this repo is 0.00751 on the 6 held-out
scenarios, and the three shipped strips measured in E21 are 0.00340-0.00562,
which is the same scale.

The gap therefore sits in the data, and E21 puts a number on how little the data
has to change: one unlucky pairing is worth +14% on the mean, and the shipped 30
contain exactly one such pairing (`building_train_1` on `fairbanks_1`, 0.04705).
The hidden 30 can contain two or three.

**What this means for rank 10.** The public top-10 line is 0.00859, which needs a
local mean near 0.0064. One pairing swing is worth +/-14% of the mean, which is
larger than the whole remaining margin, so the placement of a submission is now
mostly the luck of the hidden pairing, not the controller. The controller work
is closed at 0.00751; further local tuning would be fitting the pairing, not the
policy.


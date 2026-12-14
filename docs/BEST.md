# Best known scores

Target: beat the owner's best real submission (0.01091) and reach the top 10
(0.00859 on 2026-12-12). Lower is better.

## Submission log (do not delete; old state stays recoverable)

| what | value |
|---|---|
| old best submission ref | **59619905** |
| old best public score | **0.01091** (rank 769) |
| old best description | Model-inversion policy, 30 training scenarios local MAE 0.00815 |
| old best date | 2026-12-09 21:09:20 |
| old best kernel | shubhambollu/smart-buildings-model-inversion |
| old best code | `src/mi_policy.py` (unchanged from that notebook), copy in `src/owner_kernels/mi/` |
| second submission ref | 59601919, 0.12584 (occupancy v2) |
| third submission ref | 59503450, 0.10976 (PID v1) |
| new submission (2026-12-13) | ref **59828881**, kernel `shubhambollu/smart-buildings-mv2-early` v1, `EarlyRecoveryPolicy`, public **0.01086** (rank 801) |
| current best public | **0.01086** (ref 59828881), old 0.01091 (ref 59619905) |

A ref can be downloaded again with `kaggle competitions submissions -c
neurips-2026-smart-buildings`; the owner's notebook survives in
`src/owner_kernels/mi/`, so the 0.01091 state cannot be lost even if a new
submission scores worse. Kaggle keeps the best public score on the leaderboard,
not the latest one.

## The owner's real submissions (Kaggle API, 2026-12-12)

| date | message | public score |
|---|---|---|
| 2026-12-09 21:09 | Model-inversion policy, 30 training scenarios local MAE 0.00815 | **0.01091** (best, rank 769) |
| 2026-12-09 12:48 | Occupancy v2: 2K setback and 1h recovery | 0.12584 |
| 2026-12-07 17:32 | PID baseline v1 | 0.10976 |

The kernel named in the brief, `shubhambollu/smart-buildings-occupancy-v2`
version 1, is the "Occupancy v2" row: **0.12584**. The owner already has much
better than that: 0.01091 from the model-inversion kernel.

The model-inversion notebook scored 0.00815 on the 30 training scenarios and
0.01091 on the hidden set, so it loses about 34% when it meets new buildings
and new weather. That gap is the thing to attack: fixing it is worth more than
any further fitting to the 30 shipped scenarios.

## Local numbers (this repo)

| policy | scenarios | steps | score |
|---|---|---|---|
| `mi` on the held-out set, all 6 | 6 | 8640 | **0.00766** (worst 0.01513 new-building cold, best 0.00297) |
| `mi` on the three hardest shipped scenarios | 3 | 8640 | 0.0208 (0.04705 / 0.00852 / 0.00681) |
| `pid_water` (kit baseline) on all 30 shipped | 30 | 8640 | 0.0297 (shipped `baseline_returns.json`) |
| `smart` (my rule-based v1) | 3 | 864 | 0.253 (3-day runs, not comparable) |

Best local file: `src/mi_policy.py` (class `ModelInversionPolicy`), unchanged
from the owner's notebook. That is still the best state: every variant measured
so far is the same or worse.

## Controller v2 (2026-12-13)

New file `src/mv2_policy.py`. Two changes, measured one at a time on the fixed
set, both with comfort and fuel reported so the trade is visible. Plan and the
reasoning for choosing this line are in `docs/CONTROLLER_V2.md`.

| variant | change | set | steps | score | comfort |
|---|---|---|---|---|---|
| `mv2` | per-zone learned band inset (0.28/0.26 K -> 0.04 K where a zone tracks) | 6 held-out | 2,880 | 0.00872 against mi 0.00876 (-0.5%) | unchanged |
| **`mv2_early`** | `start_capacity` 0.75 -> 0.5, recovery starts earlier | 6 held-out | 2,880 | **0.00857** against mi 0.00876 (**-2.2%**) | -28..-1 against -29..0, better |
| `mv2_early` | same | building_train_1/fairbanks_1 | 2,880 | **0.05390** against mi 0.05435 (-0.8%) | -28 against -29 |
| **`mv2_early`** | same, full length | 6 held-out | 8,640 | **0.00751** against mi 0.00766 (**-2.0%**) | better on both cold scenarios |
| **`mv2_early`** | same, full length | building_train_1/fairbanks_1 | 8,640 | **0.04678** against mi 0.04705 (-0.6%) | -48, energy 542 against 538 |

## New best, verified at full length (2026-12-13)

**Best local state: `src/mv2_policy.py`, class `EarlyRecoveryPolicy`, name
`mv2_early`.** It is `AdaptiveBandPolicy` with two changes on top of the
owner's `mi`: the planner target is per zone and learned from each zone's own
band error (round 1), and `start_capacity` is 0.5 instead of 0.75 so the
morning recovery starts earlier (round 2). Everything else, including the whole
plant layer, is `mi` unchanged.

| score | value | against `mi` |
|---|---|---|
| 6 held-out scenarios, 8,640 steps | **0.00751** | 0.00766, **-2.0%** |
| building_train_1/fairbanks_1, 8,640 steps | **0.04678** | 0.04705, -0.6% |
| worst scenario, 0601/fairbanks_3 | 0.01437 | 0.01513, -5.0% |
| comfort on fairbanks_3 | -29.1 | -31 or worse under `mi` at full length |

Per scenario, 8,640 steps, `out/r3_held_full` and `out/r3_train_full` against
the `mi` references from the old chat:

| scenario | mi | mv2_early | delta | prod | eng |
|---|---|---|---|---|---|
| 0601/fairbanks_3 | 0.01513 | **0.01437** | -5.0% | -29.1 | 142 |
| 0603/singapore_5 | 0.01159 | 0.01159 | 0.0% | -8.7 | 384 |
| 0604/atlanta_4 | 0.00663 | 0.00663 | 0.0% | -4.7 | 218 |
| 0603/denver_4 | 0.00532 | **0.00523** | -1.7% | -6.6 | 122 |
| 0601/phoenix_7 | 0.00430 | **0.00429** | -0.2% | -4.7 | 136 |
| 0604/atlanta_7 | 0.00297 | **0.00292** | -1.7% | -2.0 | 90 |
| **6 mean** | **0.00766** | **0.00751** | **-2.0%** | | |
| train_1/fairbanks_1 | 0.04705 | **0.04678** | -0.6% | -48 | 542 |

### How to re-run it

From `D:\Buff_AI\smart-buildings`, held-out set:

```
.venv/Scripts/python.exe -u src/run_eval.py --policies mv2_early --workers 3 \
  --steps 8640 --scenarios-dir starter-kit/smart_buildings/heldout_v2 \
  --out out/r3_held_full --tag r3held > out/log_r3_held_full.txt 2>&1
```

Arctic case (default scenarios dir, one building):

```
.venv/Scripts/python.exe -u src/run_eval.py --policies mv2_early --workers 3 \
  --steps 8640 --buildings building_train_1 --weathers fairbanks_1 \
  --out out/r3_train_full --tag r3train > out/log_r3_train_full.txt 2>&1
```

Wall time 2,311 s for 6 held-out scenarios and 1,079 s for fairbanks_1, about
57 min in total at 3 workers. Results: `out/r3_held_full/<building>/<weather>/
mv2_early/summary.json`, same shape for the train tree. Determinism is
confirmed: a repeated run reproduces these values to the last digit.

To compare against `mi` again, add `mi` to `--policies` in the same sweep; do not
compare this run with a different worker count or step count.

Round 3 (`mv2_c3`, `start_capacity` 0.35, one knob further) was screened at
0.00856 against 0.00857 on the same 6 scenarios: flat, -0.1%. It gains 1.0% on
fairbanks_3 and loses 2.1% on denver_4. So `mv2_early` stays the best state, and
the recovery knob has no room left (E17).

At full length, round 3 is 0.00749 against 0.00751 for `mv2_early` (E18):
-0.27%, under the 1% the stop rule asks for and far under the 2% that would buy
another round. **The controller line is closed. The best state is `mv2_early` at
0.00751 at 8,640 steps, command above, results in `out/r3_held_full`.**

**Where this lands if submitted:** the notebook scored 0.00815 locally and
0.01091 public, so the local-to-public factor is 1.339. 0.00751 x 1.339 gives
about 0.0101, which beats his 0.01091 but is still short of the 0.00859 top-10
line. To reach 0.00859 at that factor the local held-out mean must fall to
0.0064. Nothing is submitted.

### Measured result of the submission (2026-12-14)

`mv2_early` scored **0.01086** public (ref 59828881, rank 801 of 1,059).

| item | value |
|---|---|
| public score | 0.01086 |
| rank | 801 |
| against old best 0.01091 | better by 0.00005 (-0.46%) |
| against top-10 line 0.00857 (2026-12-14) | worse |
| local-to-public factor | 0.01086 / 0.00751 = 1.446 |

The 1.446 factor is higher than the 1.339 of `mi`. The gain measured locally
(-2.0%) became a public gain of 0.46%. So the held-out set under-predicts the
hidden set for this change, and the controller line gives no more. The top-10
line moved down to 0.00857 on 2026-12-14 (rank 1 is 0.00816).


| variant | scenarios | steps | score |
|---|---|---|---|
| `mi` (base) | fairbanks_1 | 8640 | **0.04705** |
| `mi_lead96/144` (look-ahead) | fairbanks_1, 2 held-out | 8640 | 0.04705 (identical) |
| `mi_sc100` / `mi_sc115` (later night start) | fairbanks_1 | 8640 | 0.04715 / 0.04729 (worse) |
| `mi_ps` (price-aware cooling) | 2 held-out, 1728 | 1728 | 0.01070 against 0.00897 (19% worse) |

Where the score sits (measured, 1,728-step window, `scripts/diag_terms.py`):
comfort is 0.000-0.003 on every scenario tested, so the score is the fuel bill.
In warm weather the chiller is 92-93% of the energy term; in cold weather gas
is 91% of it. Both are at the building's own load, not a control mistake.

Split by day (E13), day 6 against day 1: fairbanks_1 0.08300 against 0.00035,
singapore_5 0.01549 against 0.00079, atlanta_4 0.00676 against 0.00023. Day 1
is cheap because it is a Sunday with no conditioning and the mildest weather,
not expensive because the model is new. So the identification start is not a
cost and no change was made to it.

Stage of the work: the controller is at its measured floor. Three changes have
been measured and rejected (night gas, start capacity, price-aware cooling) and
the day split closes the identification start. Nothing measured so far beats
`mi`, so the best state to submit remains his 0.01091.

Held-out result trees: `out/heldout_v2/<building>/<weather>/<policy>/summary.json`.
Held-out scenarios: `starter-kit/smart_buildings/heldout_v2`.

## Transfer loss, measured (E19)

The tail stress set (largest footprint inside the limit x the coldest, hottest
and most humid strips, `mi`, 8,640 steps) scores **0.05018** against the 0.00815
training mean: 6.2 times, not the 1.34 of the public gap. So the hidden set is
not made of extremes. But one such scenario in 30 adds +0.0035 to the mean,
which is +43%, so two or three hard scenarios reproduce the 34% gap exactly.

| tail scenario | mi | against 0.00815 | comfort | energy |
|---|---|---|---|---|
| 0603/fairbanks_1 | 0.11331 | 13.9x | -451 | 1059 |
| 0603/phoenix_5 | 0.02533 | 3.1x | -29 | 818 |
| 0603/singapore_4 | 0.01189 | 1.5x | -8 | 396 |

The mix of the hidden set is the cause (E21). Same three shipped buildings, each
on its shipped strip and on a harder one, `mi` at 8,640 steps:

| building | shipped strip | score | harder strip | score | ratio |
|---|---|---|---|---|---|
| train_8 | denver_6 | 0.00340 | fairbanks_1 | 0.04244 | 12.5x |
| train_7 | denver_5 | 0.00450 | singapore_2 | 0.00613 | 1.36x |
| train_4 | denver_2 | 0.00562 | phoenix_5 | 0.01309 | 2.33x |
| mean | | 0.00451 | | 0.02055 | **4.56x** |

So a slightly harder pairing reproduces the 1.339 public gap, and one bad pairing
in 30 is worth +14% of the mean. His local 0.00815 is on the same ruler as the
leaderboard (same formula, 30 scenarios, 8,640 steps, deterministic; the kit
refuses other step counts), so the gap is data, not measurement (E22).

Building identity is ruled out as the cause (E20). The two unused definitions
that can be generated, `0501` and `0502`, score **0.00285** on `denver_4`
against 0.00815 for the 30 shipped scenarios and 0.00532 for `building_0603` on
the same strip. `building_0500` cannot be generated: the kit's guard rejects
seed 500 for zones under 20 m2. Unseen buildings are cheaper, not dearer, and
`mv2_early` transfers to them without loss (0.00282).

## Submission rule

Submit only when a full 30-scenario local run at 8,640 steps beats 0.01086 by
more than noise, and prefer a margin of at least 5%, because the hidden set
does not look like the training set.

# Controller v2 — plan

## What the old work proved, in one paragraph

The tuned model-inversion controller (`src/mi_policy.py`) sits at 0.00766 mean over
the 6 held-out scenarios at 8,640 steps. 96-100% of every scenario is fuel spent
holding the comfort band; comfort regret is 0.000-0.003. Day 1 is cheap, so the
zone model identifies the building inside the first occupied day and the
hardcoded identification start is not a cost. Night setback, start capacity and
time-of-use shifting are all measured and all worse. So the only lever left is
**fuel per held degree**: the policy must hold the same band with less heat and
less cooling.

## Which of the three options, and why

Chosen: **(c) a policy that learns the band edge per zone**, with the fuel-side
inset learned per zone from each zone's own tracking error.

Why not (a), a learned dynamics model trained across many buildings: it needs a
new generator sweep, a training set built from the generator, a model with an
ensemble and a widening horizon, and then a planner rewrite. That is days of
compute on one 2-vCPU box, and the old chat already measured that the existing
grey-box model predicts well enough to keep comfort at 0.000. A bigger model
buys accuracy the score does not currently charge for.

Why not (b), refit the zone model every few hours: E13 measured that the model
reaches steady behaviour on the first occupied day, so a faster refit attacks a
cost that is already about zero.

Why (c): it is the one mechanism in the whole history that changes fuel without
touching comfort, and the old docs already name it as the only remaining lever.
`mi` holds every zone 0.28 K above the low edge and 0.26 K below the high edge,
all the time, on every zone, because a few zones cannot track tighter. The 0.28 K
is paid in gas on 39 zones in Fairbanks, and the 0.26 K is paid in chiller where
the cooling load is proportional to the indoor-outdoor difference (3.3 K in
Singapore, so 0.26 K is ~8% of the conduction load). Both sides are free in the
reward: the comfort band charges nothing inside the band.

## The mechanism (round 1)

New file `src/mv2_policy.py`, class `AdaptiveBandPolicy`, registered as `mv2`.
It keeps `mi`'s plant-inversion layer unchanged, so the only difference is the
planner target:

* Every step the zones are actually being held (occupied, or inside the 8 h
  recovery window), record each zone's error outside the band:
  `e_lo = max(0, lo - x)`, `e_hi = max(0, x - hi)`, as a 6 h exponential mean.
* Per-zone inset: `margin_lo_i = clip(2.5 * mean(e_lo_i), 0.04, 0.28)`, and the
  same on the high side with a 0.26 K cap.
* The planner aims at `[lo + margin_lo, hi - margin_hi]` per zone instead of one
  building-wide 0.28 / 0.26.

It starts exactly at `mi` and may only ever shrink a margin, so it can only
spend less fuel. If a zone then leaves the band, its error grows and the margin
returns by itself. This is a closed loop on the one quantity comfort is charged
for, not a setting.

## What I measure

Same fixed set and same steps as the old chat, both policies in the same sweep so
the comparison is bit-exact: same buildings, same weather strips, same step
count, same worker count.

* Fixed set: `building_train_1/fairbanks_1` (cold, gas), `building_0601/phoenix_7`
  and `building_0603/singapore_5` (warm, chiller), `building_0601/fairbanks_3`
  (cold, new building). Plus the other three held-out scenarios for a mean.
* Terms from `summary.json`: score, `total_normalized_productivity_regret`
  (comfort), `total_normalized_energy_cost` (fuel), `total_normalized_carbon_emission`.
* Win rule: fuel and carbon down, comfort term not up by more than 5%, on every
  scenario. A mean that hides one losing climate does not count.

## Rounds

| round | change (one only) | set | steps | wall time on this PC | result |
|---|---|---|---|---|---|
| R1 | per-zone learned band inset, both sides | 6 held-out + fairbanks_1, 2 policies | 2,880 (10 days) | 27 min at 3 workers | **done: mean 0.00872 against 0.00876, -0.5%, comfort unchanged** (E14) |
| R2 | `start_capacity` 0.75 -> 0.5, so the recovery starts earlier | 6 held-out + fairbanks_1, 3 policies | 2,880 | 25 min | **done: held-out mean 0.00857 against 0.00876, -2.2%; worst cold scenario -5.2%; comfort better on both cold scenarios** (E15) |
| R2 full length | no change: `mv2_early` at 8,640 steps on the same 7 | 7 scenarios | 8,640 | 57 min at 3 workers | **done: held-out mean 0.00751 against 0.00766, -2.0%; fairbanks_1 0.04678 against 0.04705; the 10-day gain held at 30 days** (E16) |
| R3 | `start_capacity` 0.5 -> 0.35, the same knob one step further | 6 held-out | 2,880 | 15 min | **done: 0.00856 against 0.00857, -0.1%; fairbanks_3 -1.0% but denver_4 +2.1%; the knob is spent** (E17) |
| R3 full length | no change | 6 held-out | 8,640 | 43 min | **done: 0.00749 against 0.00751, -0.27%. Line closed** (E18) |
| R4 | only if R3 gains: split the recovery start per zone, so the zones furthest from the band begin first instead of the whole building firing on the worst zone | 7 scenarios | 2,880 then 8,640 | 20 min then 57 min | |

R1 says the band edge is worth about 0.5%, not the 20% that is needed, and the
probe in E14 says why: the inset only pays where the plant has headroom, and
the load there does not depend on 0.22 K of setpoint. R2 therefore stops
chasing the setpoint and goes after the one term with real money in it, the
heating shortfall in the morning recovery that `mi` already shows and cannot
close with the plant at its limit.

`mv2` has to land under 0.0064 on the held-out mean to reach 0.00859 public at
his measured 34% transfer loss. Neither round is near that yet, so nothing is
submitted and the kernel is untouched.

R3 is the same knob moved again, not a new structure: the gain of round 2 sits
entirely on the one scenario whose recovery is short of the band, so the honest
next step is to ask whether that recovery is now early enough or still late.
The stop rule for this line: two rounds in a row that gain less than 1% on the
fixed set, or a held-out mean of 0.0064.

## Stopping rule and where the line stands

* Round 1 gained 0.5%: not enough on its own, one more round allowed.
* Round 2 gained 2.2% on the 10-day screen and 2.0% at full length: the line
  continues.
* Stop that triggers a report either way: two rounds in a row below 1%, or the
  0.0064 held-out mean. At 2% per round, four more rounds are needed for 0.0064,
  and the effect is concentrated in one scenario, so it is likely to flatten
  before that. The transfer loss below is the larger term.
* Round 3 gained 0.27% at full length. That is the first round under 1% and it
  is far under the 2% needed to justify another knob, so the line is closed at
  `mv2_early`, 0.00751, and the work moves to transfer loss.

## Transfer loss: local 0.00815 became public 0.01091

That is a factor of 1.339, and it is worth more than every round so far. The
obvious explanation, that new buildings and weather cost 34%, does not survive
contact with the numbers: `mi` scores 0.00766 on my 6 held-out scenarios, which
is *lower* than the 0.00815 it scores on the 30 shipped ones. A set I built to
be different is not harder. So the gap is not "unseen buildings" in general.

The most likely single cause: the hidden set contains scenarios at the edges of
the generator's range, and the metric is a plain mean over scenarios, so a few
scenarios scoring twice the mean lift it by the 30% observed. The evidence in
this repo points the same way: the worst scenario here, 0601/fairbanks_3, sits
at 0.01437 against a 0.00751 mean, so 2 of 6 scenarios carry 55% of the total.
A hidden set with three such scenarios and no easy atlanta ones reproduces the
1.34 factor without any new failure mode.

The test was run (E19): 3 stress scenarios at the edge of the shipped range,
`mi` at 8,640 steps, largest footprint inside the limit (0603) x the coldest
strip (`fairbanks_1`), the hottest dry strip (`phoenix_5`) and the hottest humid
one (`singapore_4`).

Measured: 0.11331 / 0.02533 / 0.01189, mean **0.05018**, which is **6.2 times**
the 0.00815 training mean, not 1.34. So the hidden set is not composed of
extremes. But one such scenario in 30 adds +0.0035 to the mean (+43%), so two or
three hard scenarios are enough to explain the whole gap. The tail is a
sufficient cause and cannot be ruled out; it is not proven either.

Two facts from that run matter more than the ratio:

* On the cold extreme the cost is the plant, not the controller: comfort -451
  with energy 1059. The heating plant cannot hold the band at -42 C in that
  building, so no policy change recovers it.
* The same building scores 0.0053 on denver_4 and 0.1133 on fairbanks_1, a
  factor of 21. The mix of the hidden set therefore moves the mean far more than
  any controller change, which is why a 1.34 factor is plausible from a slightly
  harder mix.

The remaining untested axis inside the kit is the building definitions 0500,
0501 and 0502, which no shipped and no held-out scenario uses. Their envelope is
unknown and E19 shows the envelope and the weather set the score. That is the
next test, not another knob.

Footprint trap: keep the new footprints inside the shipped range. An oversized
footprint exhausts the 16 GB of this PC. Any new `config.gin` needs forward
slashes, because gin reads a backslash as an escape.

## Machine budget

* 3 workers maximum (16 GB, about 2.5 GB per simulator). The PC is free now, but
  the rule stays because the owner may start a job.
* One 2,880-step run is 0.12-0.28 s per step: 6-13 min. One 8,640-step run is
  17-40 min.
* Generator traps respected: footprints stay in the shipped 350-370 x 185-200
  range (memory), and any new `config.gin` gets forward slashes (gin escapes).
  R1 and R2 need no new scenarios, so neither trap is touched.

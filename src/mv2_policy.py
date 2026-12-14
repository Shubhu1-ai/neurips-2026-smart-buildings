"""Controller v2: model inversion with a per-zone learned comfort-band inset.

Why this and not a new dynamics model
-------------------------------------
The old measurements say the zone model is already good enough that comfort
costs 0.000-0.003, and that 96-100% of the score is the fuel bill for holding
the band. So the remaining lever is not model accuracy, it is how far from the
band edge the policy chooses to sit.

`ModelInversionPolicy` holds every zone 0.28 K above the low edge and 0.26 K
below the high edge, on every zone, at all times, because a few zones cannot
track tighter than that. The reward charges nothing anywhere inside the band, so
that inset is pure fuel: gas in a cold climate (holding 294.28 K instead of
294.0 K on 39 zones through a -40 C night), and chiller where the cooling load
follows the indoor-outdoor difference (0.26 K of a 3.3 K difference in
Singapore).

What changes
------------
One thing: the planner target becomes per zone instead of per building.

    margin_lo_i = clip(gain * mean(e_lo_i), floor, 0.28)
    margin_hi_i = clip(gain * mean(e_hi_i), floor, 0.26)

where `e_lo_i` and `e_hi_i` are the zone's own error outside the band, averaged
over the last six hours of steps in which the policy was actually holding the
building. A zone that tracks well gets a small inset and therefore less fuel; a
zone that overshoots keeps the inset it needs.

The loop is closed on the quantity comfort is charged for, so it cannot silently
trade comfort for fuel: an inset that is too small shows up as band error, and
the error raises the inset again. It starts exactly at `mi`'s numbers, and a
margin may only ever shrink from them.

The plant layer (capacity, damper, pressure, reheat and pump mapping) is taken
from `mp` unchanged, because it is not what this round tests.
"""

from __future__ import annotations

import numpy as np

from mi_policy import ModelInversionPolicy


class AdaptiveBandPolicy(ModelInversionPolicy):
    """Model inversion, with the band inset of each zone learned from its own error."""

    name = "mv2"

    # base insets: identical to mi's band_lo / band_hi, which are also the caps
    margin_lo_base = 0.28
    margin_hi_base = 0.26
    # smallest inset we will ever aim at, kelvin
    margin_min = 0.04
    # kelvin of inset per kelvin of mean band error over the window
    margin_gain = 2.5
    # averaging window for the band error, in steps (6 h)
    margin_tau = 72.0
    # steps before occupancy that still count as "holding" (the recovery)
    recover_steps = 96

    def reset(self) -> None:
        super().reset()
        n = self.n_zone
        self._err_lo = np.zeros(n)
        self._err_hi = np.zeros(n)
        self._margin_lo = np.full(n, self.margin_lo_base)
        self._margin_hi = np.full(n, self.margin_hi_base)
        self._n_hold = 0

    # ---------------------------------------------------------------- learning
    def _learn_margins(self, y: np.ndarray, occupied: bool) -> None:
        """Update each zone's band error and the inset it implies."""
        holding = occupied or self._steps_to_start_obs <= self.recover_steps
        if not holding:
            return
        lo = self.comfort_lo
        hi = self.comfort_hi
        e_lo = np.maximum(lo - y, 0.0)
        e_hi = np.maximum(y - hi, 0.0)
        a = 1.0 / self.margin_tau
        self._err_lo += a * (e_lo - self._err_lo)
        self._err_hi += a * (e_hi - self._err_hi)
        self._margin_lo = np.clip(
            self.margin_gain * self._err_lo, self.margin_min, self.margin_lo_base
        )
        self._margin_hi = np.clip(
            self.margin_gain * self._err_hi, self.margin_min, self.margin_hi_base
        )
        self._n_hold += 1

    # ----------------------------------------------------------------- planner
    def _plan(self, xhat: np.ndarray, t_oa: float, occupied: bool):
        n = self.n_zone
        low = self.comfort_lo + self._margin_lo
        high = self.comfort_hi - self._margin_hi
        cap_heat, cap_cool = self._caps(xhat, t_oa, self._last_tw)
        if not occupied:
            need = self._start_pressure(xhat, low, cap_heat)
            return np.where(need, cap_heat, 0.0), np.zeros(n)

        free = self._rollout(xhat, t_oa, occupied, self.horizon, 0.0)
        one = self._rollout(xhat, t_oa, occupied, self.horizon, 1.0)
        gain = np.maximum(one - free, 1e-4)
        q_lo = (low - free) / gain
        q_hi = (high - free) / gain
        q_lo = np.clip(q_lo, 0.0, np.maximum(cap_heat, 0.0))
        q_hi = np.clip(q_hi, -np.maximum(cap_cool, 0.0), 0.0)
        return q_lo, q_hi

    # ------------------------------------------------------------------- entry
    def get_action(self, obs: np.ndarray):
        obs = np.asarray(obs, dtype=np.float64)
        # The margin has to be read before _plan runs, so learn from the
        # temperatures the controller can see now, then hand over to the base.
        y = self._zone_temps(obs)
        occupied = self._occupied(obs)
        self._steps_to_start_obs = int(self._steps_to_start(obs))
        self._learn_margins(y, occupied)
        return super().get_action(obs)


class EarlyRecoveryPolicy(AdaptiveBandPolicy):
    """Round 2: one knob, the recovery starts earlier.

    The margin probe shows the heating side is where the band is actually
    missed: on a mixed-cold held-out building the zones sit about 2.5 K below
    the low edge through the holding window, and their heating margin never
    leaves its cap because the plant is at its limit.

    `start_capacity` is the fraction of plant capacity the morning-start rule
    trusts. `mi` uses 0.75 and E9 tested 1.0 and 1.15, both of which start the
    recovery *later* and both of which lost gas-time against comfort. The other
    direction was never run. At 0.5 the rule believes it has half the capacity,
    so it fires sooner: more gas through the cold hours, and a zone that is
    inside the band when occupancy begins instead of 2.5 K below it.

    One knob. Everything else is round 1's controller.
    """

    name = "mv2_early"
    start_capacity = 0.5


class DeeperRecoveryPolicy(EarlyRecoveryPolicy):
    """Round 3: the same knob once more, `start_capacity` 0.5 -> 0.35.

    The full-length run says the direction is right and not yet spent. The gain
    of round 2 lives on the one scenario whose recovery is short of the band
    (-5.0% on 0601/fairbanks_3) and is inert everywhere the plant reaches the
    band on time. If the start rule is still waiting too long, cutting its
    capacity assumption again starts that recovery sooner still, and the gain
    grows on the same scenarios. If it is now early enough, the extra gas will
    show up as a small loss on the arctic case, which is cheap to see.

    One knob. Everything else is round 2's controller.
    """

    name = "mv2_c3"
    start_capacity = 0.35

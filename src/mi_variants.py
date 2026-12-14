"""Variants of the owner's model-inversion policy, one knob changed each.

`MIShortLead` changes one thing: how far ahead the morning recovery may start.

The base policy looks up to `start_lead_max = 432` steps (36 hours) ahead. On a
Sunday evening that means it starts heating for Monday morning the moment it
senses the building is a little too cool, so in a cold climate it holds the
comfort band all weekend. Its unoccupied branch heats at full capacity, so a
shorter look-ahead means a shorter and harder recovery: fewer hours spent warm
against a -40 C outside, and less gas.
"""

from __future__ import annotations

import numpy as np

from mi_policy import ModelInversionPolicy


class MIShortLead(ModelInversionPolicy):
    """Same policy, but the recovery may start only 8 hours before occupancy."""

    name = "mi_lead96"
    start_lead_max = 96


class MIShortLead4h(ModelInversionPolicy):
    """Ablation: 4-hour look-ahead."""

    name = "mi_lead48"
    start_lead_max = 48


class MIShortLead12h(ModelInversionPolicy):
    """Ablation: 12-hour look-ahead."""

    name = "mi_lead144"
    start_lead_max = 144


class MISlowStart(ModelInversionPolicy):
    """Start the morning recovery later by trusting more of the plant's capacity.

    `start_capacity` scales the heating rate the policy assumes it will get. The
    base value (0.75) is conservative, so the recovery starts earlier than the
    plant needs and the building sits warm for extra hours. Raising it delays
    the start: less time spent warm against a cold outside, at the risk of
    arriving at the comfort band a little late.
    """

    name = "mi_sc115"
    start_capacity = 1.15


class MISlowStart2(ModelInversionPolicy):
    """Ablation: trust the plant fully (1.0) before over-trusting it (1.15)."""

    name = "mi_sc100"
    start_capacity = 1.0


class MIPriceChill(ModelInversionPolicy):
    """Cool to the cold edge of the band while power is cheap, not while it is dear.

    The reward bills electricity at a time-of-use rate that is public in the
    kit: 18 cents/kWh from 06:00 to 11:59, 20 cents from 12:00 to 18:59, and 16
    cents otherwise and all weekend. The base policy always aims at the warm
    edge of the band, so every kilowatt-hour of cooling is bought at whatever
    the clock says. This variant aims at the cold edge before noon and at the
    warm edge after it: the building is worked a little harder while power is
    cheaper, and is then allowed to drift up to the warm edge through the
    expensive afternoon.

    One knob: `shift_k`, the number of kelvin below the warm edge to aim for
    while power is cheap. 0.0 is the base policy exactly.
    """

    name = "mi_ps"
    shift_k = 2.4  # just inside the 2.46 K band, so it stops at the cold edge
    cheap_until_hour = 12.0
    cheap_all_weekend = True

    def _plan(self, xhat, t_oa, occupied):
        if not (occupied and self._cheap and self.shift_k > 0.0):
            return super()._plan(xhat, t_oa, occupied)
        low = self.comfort_lo + self.band_lo
        high = self.comfort_hi - self.band_hi - self.shift_k
        cap_heat, cap_cool = self._caps(xhat, t_oa, self._last_tw)
        free = self._rollout(xhat, t_oa, occupied, self.horizon, 0.0)
        one = self._rollout(xhat, t_oa, occupied, self.horizon, 1.0)
        gain = np.maximum(one - free, 1e-4)
        q_lo = np.clip((low - free) / gain, 0.0, np.maximum(cap_heat, 0.0))
        q_hi = np.clip(
            (high - free) / gain, -np.maximum(cap_cool, 0.0), 0.0
        )
        return q_lo, q_hi

    def get_action(self, obs):
        obs_arr = np.asarray(obs, dtype=np.float64)
        hour, day = self._hour_float(obs_arr)
        weekday_cheap = hour < self.cheap_until_hour
        self._cheap = bool(
            weekday_cheap or (self.cheap_all_weekend and day >= 5.0)
        )
        return super().get_action(obs)


class MICheapOffset(MIPriceChill):
    """Ablation: half the shift, to see if the size of the move matters."""

    name = "mi_ps12"
    shift_k = 1.2


VARIANTS = {
    cls.name: cls
    for cls in (
        MIShortLead,
        MIShortLead4h,
        MIShortLead12h,
        MISlowStart,
        MISlowStart2,
        MIPriceChill,
        MICheapOffset,
    )
}

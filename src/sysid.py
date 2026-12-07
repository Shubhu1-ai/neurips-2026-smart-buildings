"""Online vectorized thermal system identification using Recursive Least Squares (RLS)."""

from __future__ import annotations

import numpy as np


class ThermalSysID:
    """Per-zone 1st-order RC thermal model fitted online via vectorized RLS.

    Model per zone z:
        T_{z, t+1} - T_{z, t} = alpha_z * (T_oa - T_z) + beta_z * u_z + b_z

    All V zones are updated in a single vectorized NumPy pass (< 0.05 ms/step).
    """

    def __init__(
        self,
        num_zones: int,
        forgetting_factor: float = 0.995,
        init_cov: float = 10.0,
    ):
        self.num_zones = num_zones
        self.lam = forgetting_factor
        # Parameters [alpha, beta, bias] per zone: shape (V, 3)
        self.theta = np.zeros((num_zones, 3), dtype=np.float64)
        self.theta[:, 0] = 0.005  # mild envelope coupling prior
        self.theta[:, 1] = 0.05   # mild HVAC gain prior
        # Covariance P per zone: shape (V, 3, 3)
        self.P = np.broadcast_to(
            np.eye(3, dtype=np.float64) * init_cov, (num_zones, 3, 3)
        ).copy()

        self._prev_temps: np.ndarray | None = None
        self._prev_oa: float | None = None
        self._prev_u: np.ndarray | None = None
        self.updates = 0

    def reset(self) -> None:
        self._prev_temps = None
        self._prev_oa = None
        self._prev_u = None
        self.updates = 0

    def update(self, zone_temps: np.ndarray, t_oa: float, u_hvac: np.ndarray) -> None:
        """Update RLS parameters from the observed transition (t-1 -> t)."""
        if self._prev_temps is not None and self._prev_oa is not None and self._prev_u is not None:
            y = zone_temps - self._prev_temps  # (V,)
            X = np.stack(
                [
                    self._prev_oa - self._prev_temps,
                    self._prev_u,
                    np.ones(self.num_zones, dtype=np.float64),
                ],
                axis=1,
            )  # (V, 3)

            # P @ x -> (V, 3)
            Px = np.einsum("vij,vj->vi", self.P, X)
            denom = self.lam + np.sum(X * Px, axis=1)  # (V,)
            k = Px / denom[:, None]  # Kalman gain (V, 3)

            err = y - np.sum(X * self.theta, axis=1)  # (V,)
            self.theta += k * err[:, None]

            # Keep physical signs sane: alpha >= 0, beta >= 0
            self.theta[:, 0] = np.clip(self.theta[:, 0], 0.0, 0.2)
            self.theta[:, 1] = np.clip(self.theta[:, 1], 0.0, 1.0)
            self.theta[:, 2] = np.clip(self.theta[:, 2], -0.5, 0.5)

            # P = (P - k @ Px^T) / lam
            self.P = (self.P - np.einsum("vi,vj->vij", k, Px)) / self.lam
            self.updates += 1

        self._prev_temps = zone_temps.copy()
        self._prev_oa = float(t_oa)
        self._prev_u = u_hvac.copy()

    def predict_free_float(
        self, zone_temps: np.ndarray, t_oa: float, horizon: int = 6
    ) -> np.ndarray:
        """Predict zone temperatures after `horizon` steps with zero HVAC input."""
        t = zone_temps.copy()
        alpha = self.theta[:, 0]
        bias = self.theta[:, 2]
        for _ in range(horizon):
            t = t + alpha * (t_oa - t) + bias
        return t

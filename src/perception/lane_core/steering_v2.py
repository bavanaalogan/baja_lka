"""
steering_v2.py
----------------
Stanley control law as a stateless function, paired with the Kalman-
filtered (cte, heading) state from kalman_tracker.py -- the "Centerline
Generation -> Steering Controller (Stanley)" tail of the bird's-eye
pipeline.

This replaces steering.py's SteeringEstimator's own internal exponential
smoothing (LaneKalmanTracker now does that job, on the actual physical
state rather than on the already-nonlinear-combined steering angle), but
keeps a slew-rate limiter on the FINAL command as a final actuator-safety
backstop -- a statistically optimal state estimate is not the same
guarantee as "the physical actuator can move this fast," so that clamp
stays independent of whatever produced the state estimate.

Gains below are the same placeholders as steering.py's (K_GAIN, K_SOFT,
MAX_STEERING_DEG, MAX_STEER_RATE_DPS) -- duplicated rather than imported so
this module has no dependency on the legacy per-frame-smoothing estimator
it's meant to replace.
"""
from typing import Optional

import numpy as np

K_GAIN = 0.8
K_SOFT = 1.0
MAX_STEERING_DEG = 30.0
MAX_STEER_RATE_DPS = 60.0


def stanley_steering_deg(cte_m: float, heading_deg: float, speed_mps: float) -> float:
    steering_rad = np.radians(heading_deg) + np.arctan(
        (K_GAIN * cte_m) / (K_SOFT + speed_mps)
    )
    return float(np.clip(np.degrees(steering_rad), -MAX_STEERING_DEG, MAX_STEERING_DEG))


class SlewRateLimiter:
    def __init__(self, max_rate_dps: float = MAX_STEER_RATE_DPS):
        self.max_rate_dps = max_rate_dps
        self._last_value: Optional[float] = None
        self._last_t: Optional[float] = None

    def limit(self, target_deg: float, now_s: float) -> float:
        if self._last_value is None:
            self._last_value = target_deg
            self._last_t = now_s
            return self._last_value
        dt = max(now_s - self._last_t, 0.0) if self._last_t is not None else 0.0
        self._last_t = now_s
        max_delta = self.max_rate_dps * dt
        delta = float(np.clip(target_deg - self._last_value, -max_delta, max_delta))
        self._last_value = self._last_value + delta
        return self._last_value

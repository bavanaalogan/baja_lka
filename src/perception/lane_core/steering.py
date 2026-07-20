"""
steering.py
-------------
Stanley steering-law controller, ported from yolop final/lane_pipeline.py
unchanged (same gains, same smoothing/slew-rate limiting, same heading-mode
options). See lane_core/ipm.py for why "ipm" is the default heading mode
rather than the naive pixel-slope formula.

TIMING NOTE FOR STREAMING USE: `compute()`'s `now_s` parameter must be real
elapsed seconds between calls for the exponential smoothing and slew-rate
limiter to behave correctly. The original batch pipeline passed
`frame_idx / src_fps`, which is only valid for a recorded file with fixed,
perfectly regular frame spacing. A live camera has neither -- callers in
this project should pass `time.monotonic()` (or an equivalent monotonic
clock reading) instead. This class doesn't care where now_s comes from, so
that's entirely the caller's responsibility.
"""
from typing import Optional

import numpy as np

from perception.lane_core.curves import LaneCurve
from perception.lane_core.ipm import build_ipm_transform, _ipm_slope

# Stanley steering-law gains and physical limits. Hand-picked starting
# points -- tune on the actual buggy before trusting them.
K_GAIN = 0.8
K_SOFT = 1.0
MAX_STEERING_DEG = 30.0
STEERING_SMOOTHING_ALPHA = 0.3   # 0 = ignore new reading, 1 = no smoothing
MAX_STEER_RATE_DPS = 60.0        # slew-rate limit: an actuator shouldn't be asked
                                 # to swing faster than this, however noisy the input


class SteeringEstimator:
    def __init__(self, lane_width_m: float, speed_mps: float, heading_mode: str = "ipm"):
        self.lane_width_m = lane_width_m
        self.speed_mps = speed_mps
        self.heading_mode = heading_mode
        self._ipm_M = None
        self._smoothed_deg = 0.0
        self._have_estimate = False
        self._last_t: Optional[float] = None

    def compute(self, left: LaneCurve, right: LaneCurve, bottom_y: int, frame_width: int,
                frame_height: int, now_s: float = 0.0) -> dict:
        # Each curve is only a trustworthy fit over its own [y_min, y_max] --
        # the row range where boundary pixels were actually seen. bottom_y
        # (the image's bottom edge) can fall outside that range whenever a
        # boundary doesn't reach the very bottom of frame (a dark corner, the
        # buggy's own hood, etc.), and extrapolating a quadratic beyond where
        # it was fit is unbounded: this was producing cross-track errors of
        # +-100m+ on a 3m lane. Clamping to the *intersection* of both
        # domains still extrapolated both curves whenever the two domains
        # didn't overlap at all (a real and fairly common case -- e.g. one
        # boundary detected only near the horizon, the other only near the
        # camera) since the intersection was empty. Clamp each curve
        # independently to its own domain instead, so neither is ever
        # evaluated outside where it was actually fit, regardless of whether
        # the two domains overlap.
        eval_y_left = float(np.clip(bottom_y, left.y_min, left.y_max))
        eval_y_right = float(np.clip(bottom_y, right.y_min, right.y_max))

        width_px = right.x_at(eval_y_right) - left.x_at(eval_y_left)
        if width_px < frame_width * 0.05:
            return {"valid": False, "steering_deg": self._smoothed_deg,
                    "cross_track_error_m": None, "heading_deg": None}

        meters_per_px = self.lane_width_m / width_px
        center_x = (left.x_at(eval_y_left) + right.x_at(eval_y_right)) / 2.0
        cte_m_raw = (center_x - frame_width / 2.0) * meters_per_px
        # Defense in depth: even after the above, a real cross-track error
        # more than a couple of lane-widths off center almost certainly means
        # a bad fit, not reality -- don't let it through to the control law.
        cte_m = float(np.clip(cte_m_raw, -2 * self.lane_width_m, 2 * self.lane_width_m))

        # heading_mode selects how the fitted curves' slope becomes an
        # angle -- see lane_core/ipm.py: the naive "raw" formula (slope at a
        # row near the bottom of frame) multiplies the fit's curvature
        # coefficient by that row's large pixel value, so a small, ordinary
        # curvature difference swings the angle from a few degrees to well
        # past the steering clamp. "ipm" fixes this structurally (measuring
        # slope in a perspective-corrected space); "normalized" is a
        # partial, constant-factor mitigation; "raw" is the original
        # formula, kept as an explicit fallback.
        if self.heading_mode == "ipm":
            if self._ipm_M is None:
                self._ipm_M = build_ipm_transform(frame_width, frame_height)
            slopes = [s for s in (_ipm_slope(left, self._ipm_M), _ipm_slope(right, self._ipm_M))
                      if s is not None]
            heading_deg = float(np.degrees(np.arctan(np.mean(slopes)))) if slopes else 0.0
        elif self.heading_mode == "normalized":
            raw_slope = (left.slope_at(eval_y_left) + right.slope_at(eval_y_right)) / 2.0
            heading_deg = float(np.degrees(np.arctan(raw_slope * (frame_height / frame_width))))
        else:  # "raw"
            heading_deg = float(np.degrees(np.arctan(
                (left.slope_at(eval_y_left) + right.slope_at(eval_y_right)) / 2.0
            )))
        eval_y = (eval_y_left + eval_y_right) / 2.0

        steering_rad = np.radians(heading_deg) + np.arctan(
            (K_GAIN * cte_m) / (K_SOFT + self.speed_mps)
        )
        raw_deg = float(np.clip(np.degrees(steering_rad), -MAX_STEERING_DEG, MAX_STEERING_DEG))

        if not self._have_estimate:
            self._smoothed_deg = raw_deg
            self._have_estimate = True
            self._last_t = now_s
        else:
            candidate = (STEERING_SMOOTHING_ALPHA * raw_deg
                         + (1 - STEERING_SMOOTHING_ALPHA) * self._smoothed_deg)
            candidate = float(np.clip(candidate, -MAX_STEERING_DEG, MAX_STEERING_DEG))

            # Slew-rate limit on top of the exponential smoothing: whatever
            # the upstream cause (real fast maneuvering vs. residual per-
            # frame fit noise), an actuator shouldn't be commanded to swing
            # faster than a physical steering rack can move.
            dt = max(now_s - self._last_t, 0.0) if self._last_t is not None else 0.0
            self._last_t = now_s
            if dt > 0:
                max_delta = MAX_STEER_RATE_DPS * dt
                delta = float(np.clip(candidate - self._smoothed_deg, -max_delta, max_delta))
                candidate = self._smoothed_deg + delta

            self._smoothed_deg = candidate

        return {"valid": True, "steering_deg": self._smoothed_deg,
                "cross_track_error_m": cte_m, "heading_deg": heading_deg,
                "cross_track_error_raw_m": cte_m_raw, "width_px": float(width_px),
                "eval_y": eval_y}

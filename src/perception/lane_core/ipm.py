"""
ipm.py
--------
Approximate, UNCALIBRATED bird's-eye (inverse perspective mapping) view.
Ported from yolop final/lane_pipeline.py unchanged.

No real camera intrinsics/extrinsics are available -- this assumes a flat
road and picks a plausible forward-facing trapezoid, so the warped space's
absolute scale is arbitrary. It removes row-dependent perspective
compression, which is what let a small fit-curvature difference swing the
raw heading term from a few degrees to well past the steering clamp (see
lane_core/steering.py) -- the warped slope should be read as "proportional
to real curvature," not as a calibrated real-world angle.

The fixed trapezoid fractions below are tuned to one camera's framing and
WILL need re-calibrating against the real stereo camera's actual mounting/
FOV once hardware is available (see the project plan's Phase 5).
"""
import numpy as np
import cv2

IPM_SRC_TOP_FRAC = 0.60
IPM_SRC_TOP_HALF_WIDTH_FRAC = 0.10
IPM_SRC_BOTTOM_HALF_WIDTH_FRAC = 0.48
IPM_WARPED_SIZE = (400, 600)  # (width, height)


def build_ipm_transform(frame_w: int, frame_h: int) -> np.ndarray:
    src = np.float32([
        [frame_w / 2 - frame_w * IPM_SRC_TOP_HALF_WIDTH_FRAC, frame_h * IPM_SRC_TOP_FRAC],
        [frame_w / 2 + frame_w * IPM_SRC_TOP_HALF_WIDTH_FRAC, frame_h * IPM_SRC_TOP_FRAC],
        [frame_w / 2 + frame_w * IPM_SRC_BOTTOM_HALF_WIDTH_FRAC, frame_h - 1],
        [frame_w / 2 - frame_w * IPM_SRC_BOTTOM_HALF_WIDTH_FRAC, frame_h - 1],
    ])
    ww, wh = IPM_WARPED_SIZE
    dst = np.float32([[0, 0], [ww - 1, 0], [ww - 1, wh - 1], [0, wh - 1]])
    return cv2.getPerspectiveTransform(src, dst)


def _warp_points(ys, xs, M):
    pts = np.stack([xs, ys], axis=1).astype(np.float32).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(pts, M).reshape(-1, 2)
    return warped[:, 1], warped[:, 0]  # (ys_warped, xs_warped)


def _ipm_slope(curve, M):
    if curve.raw_ys is None or len(curve.raw_ys) < 3:
        return None
    ys_w, xs_w = _warp_points(curve.raw_ys, curve.raw_xs, M)
    valid = np.isfinite(ys_w) & np.isfinite(xs_w)
    ys_w, xs_w = ys_w[valid], xs_w[valid]
    if len(ys_w) < 3 or (ys_w.max() - ys_w.min()) < 5:
        return None
    a, b, _ = np.polyfit(ys_w, xs_w, 2)
    eval_y_w = float(ys_w.max())  # nearest-the-vehicle row, in warped space
    return 2 * a * eval_y_w + b


def invert_transform(M: np.ndarray) -> np.ndarray:
    return np.linalg.inv(M)


def warp_to_birdeye(frame_bgr: np.ndarray, prob_map: np.ndarray, M: np.ndarray):
    """
    Dense warp of BOTH the color frame and the lane-line probability map
    into the same fixed bird's-eye canvas (IPM_WARPED_SIZE), so downstream
    boundary extraction, color/whiteness checks, and curve fitting all
    operate in one consistent coordinate system instead of perspective-
    space extraction plus a separate after-the-fact warp used only for
    heading (the earlier, narrower use of IPM in this project).

    Returns (warped_frame_bgr, warped_prob_map), both shaped IPM_WARPED_SIZE
    (height, width order matches cv2's (width, height) size convention
    handled internally).
    """
    ww, wh = IPM_WARPED_SIZE
    warped_frame = cv2.warpPerspective(frame_bgr, M, (ww, wh))
    warped_prob = cv2.warpPerspective(prob_map.astype(np.float32), M, (ww, wh), flags=cv2.INTER_LINEAR)
    return warped_frame, warped_prob

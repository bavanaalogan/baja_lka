"""
lane_detection_node.py
-------------------------
Streaming (not batch-video) lane detection + steering: consumes one frame at
a time from a live frame source -- a real camera eventually, or (since no
camera hardware is attached to this dev machine yet) mocks/mock_camera_stream.py
replaying a recorded video -- and runs it through the same perception +
control core validated in yolop final/lane_pipeline.py, timed off a
monotonic clock instead of a known recorded frame rate.

This does not publish onto a message bus (that infrastructure is a later
phase); `process()` just returns a plain result dict, so this can be driven
standalone for the Phase 1 regression check and later wrapped by whatever
process/threading layer ends up gating it.
"""
from typing import Optional

import numpy as np
import torch

from perception.lane_core.curves import LaneCurve, fit_lane_curve
from perception.lane_core.boundary_extraction import split_left_right
from perception.lane_core.calibration import LaneWidthCalibrator
from perception.lane_core.steering import SteeringEstimator
from perception.lane_core.model_runtime import load_model, run_inference

RECONSTRUCTED_CONFIDENCE_SCALE = 0.5  # a reconstructed boundary is a guess


class LaneDetectionNode:
    def __init__(self, weights_path: str, device, img_size: int = 640,
                 lane_width_m: float = 3.0, speed_mps: float = 5.0,
                 heading_mode: str = "ipm"):
        self.img_size = img_size
        self.device = device
        self.half = device.type != "cpu"
        self.model = load_model(weights_path, device)
        if self.half:
            self.model.half()

        # Warm up CUDA/cuDNN kernel selection once, here at node startup,
        # instead of letting the first real frame eat that one-time cost.
        if device.type != "cpu":
            dummy = np.zeros((img_size, img_size, 3), dtype=np.uint8)
            with torch.no_grad():
                run_inference(self.model, dummy, img_size, device, self.half)

        self.calibrator = LaneWidthCalibrator()
        self.steering = SteeringEstimator(lane_width_m=lane_width_m, speed_mps=speed_mps,
                                           heading_mode=heading_mode)
        self.last_left: Optional[LaneCurve] = None
        self.last_right: Optional[LaneCurve] = None

    def process(self, frame_bgr: np.ndarray, now_s: float, return_debug: bool = False) -> dict:
        """One frame in, full pipeline result out.

        `now_s` must be real elapsed seconds (e.g. time.monotonic()) for a
        live stream -- see steering.py's timing note. Passing
        frame_idx/src_fps instead reproduces the original batch pipeline's
        behavior exactly, which is what the Phase 1 regression check uses
        to verify this port didn't change any of the underlying math.
        """
        h0, w0 = frame_bgr.shape[:2]
        mask, conf_map = run_inference(self.model, frame_bgr, self.img_size, self.device, self.half)
        split_result = split_left_right(mask, conf_map, w0, h0, frame_bgr, return_debug=return_debug)
        if return_debug:
            (ly, lx, lc), (ry, rx, rc), split_debug = split_result
        else:
            (ly, lx, lc), (ry, rx, rc) = split_result
            split_debug = None

        left = fit_lane_curve(ly, lx, lc) if len(ly) else None
        right = fit_lane_curve(ry, rx, rc) if len(ry) else None
        left_source = "direct" if left is not None else "none"
        right_source = "direct" if right is not None else "none"

        if left is not None and right is not None:
            self.calibrator.observe(left, right)
        elif left is not None and right is None:
            right_coeffs, right_ys, right_xs = left.shifted(lambda y: self.calibrator.width_at(y, w0))
            right = LaneCurve(right_coeffs, left.y_min, left.y_max,
                               confidence=left.confidence * RECONSTRUCTED_CONFIDENCE_SCALE,
                               reconstructed=True, raw_ys=right_ys, raw_xs=right_xs)
            right_source = "reconstructed"
        elif right is not None and left is None:
            left_coeffs, left_ys, left_xs = right.shifted(lambda y: -self.calibrator.width_at(y, w0))
            left = LaneCurve(left_coeffs, right.y_min, right.y_max,
                              confidence=right.confidence * RECONSTRUCTED_CONFIDENCE_SCALE,
                              reconstructed=True, raw_ys=left_ys, raw_xs=left_xs)
            left_source = "reconstructed"

        if left is None and right is None:
            left, right = self.last_left, self.last_right
            left_source = right_source = "held"

        valid = left is not None and right is not None
        if valid:
            result = self.steering.compute(left, right, h0 - 1, w0, h0, now_s=now_s)
            confidence = (left.confidence + right.confidence) / 2.0
            self.last_left, self.last_right = left, right
        else:
            result = {"valid": False, "steering_deg": self.steering._smoothed_deg,
                      "cross_track_error_m": None, "heading_deg": None}
            confidence = 0.0

        return {
            "mask": mask, "conf_map": conf_map,
            "left": left, "right": right,
            "left_source": left_source, "right_source": right_source,
            "valid": valid, "result": result, "confidence": confidence,
            "split_debug": split_debug,
        }

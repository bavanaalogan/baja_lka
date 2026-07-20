"""
visualization.py
-------------------
Drawing helpers for a LaneDetectionNode result, ported unchanged from
yolop final/lane_pipeline.py. Not part of lane_core -- a deployed node
doesn't need to render an overlay, just publish the steering result -- but
useful for demo/debug runs where a human wants to see what the pipeline saw.
"""
import cv2
import numpy as np

from perception.lane_core.curves import LaneCurve


def draw_lane(frame, left: LaneCurve, right: LaneCurve):
    h = frame.shape[0]
    y0 = max(left.y_min, right.y_min)
    y1 = min(left.y_max, right.y_max)
    if y1 <= y0:
        y0, y1 = int(h * 0.5), h - 1
    ys = np.linspace(y0, y1, 40)

    left_pts = np.stack([left.x_at(ys), ys], axis=1).astype(np.int32)
    right_pts = np.stack([right.x_at(ys), ys], axis=1).astype(np.int32)

    overlay = frame.copy()
    polygon = np.concatenate([left_pts, right_pts[::-1]], axis=0)
    cv2.fillPoly(overlay, [polygon], (0, 200, 0))
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, dst=frame)

    for curve, pts, color in ((left, left_pts, (255, 120, 0)), (right, right_pts, (0, 120, 255))):
        if curve.reconstructed:
            for i in range(0, len(pts) - 1, 3):  # dashed: draw every-other segment
                cv2.line(frame, tuple(pts[i]), tuple(pts[min(i + 1, len(pts) - 1)]), color, 3)
        else:
            cv2.polylines(frame, [pts], False, color, 3)
    return frame


def _draw_curve_pair(frame, left_pts, right_pts, left_reconstructed, right_reconstructed):
    overlay = frame.copy()
    polygon = np.concatenate([left_pts, right_pts[::-1]], axis=0)
    cv2.fillPoly(overlay, [polygon], (0, 200, 0))
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, dst=frame)

    for pts, reconstructed, color in ((left_pts, left_reconstructed, (255, 120, 0)),
                                       (right_pts, right_reconstructed, (0, 120, 255))):
        if reconstructed:
            for i in range(0, len(pts) - 1, 3):
                cv2.line(frame, tuple(pts[i]), tuple(pts[min(i + 1, len(pts) - 1)]), color, 3)
        else:
            cv2.polylines(frame, [pts], False, color, 3)
    return frame


def draw_birdeye_lane_on_frame(frame, left: LaneCurve, right: LaneCurve, M_inv):
    """
    Draws a lane pair that was fitted in BIRD'S-EYE (warped) coordinates
    onto the ORIGINAL perspective frame: samples each curve in its own
    warped coordinate space, inverse-warps the sampled points back to
    perspective coordinates via M_inv (see ipm.invert_transform), then
    draws the same fill+outline style as draw_lane -- so the output video
    still looks like a normal annotated dashcam view, not a bird's-eye
    canvas, regardless of which coordinate space the fit actually happened
    in.
    """
    y0 = max(left.y_min, right.y_min)
    y1 = min(left.y_max, right.y_max)
    if y1 <= y0:
        y0 = min(left.y_min, right.y_min)
        y1 = max(left.y_max, right.y_max)
        if y1 <= y0:
            return frame
    ys_w = np.linspace(y0, y1, 40)

    left_pts_w = np.stack([left.x_at(ys_w), ys_w], axis=1).astype(np.float32).reshape(-1, 1, 2)
    right_pts_w = np.stack([right.x_at(ys_w), ys_w], axis=1).astype(np.float32).reshape(-1, 1, 2)
    left_pts = cv2.perspectiveTransform(left_pts_w, M_inv).reshape(-1, 2).astype(np.int32)
    right_pts = cv2.perspectiveTransform(right_pts_w, M_inv).reshape(-1, 2).astype(np.int32)

    return _draw_curve_pair(frame, left_pts, right_pts, left.reconstructed, right.reconstructed)


def draw_birdeye_lane_on_warped(warped_frame, left: LaneCurve, right: LaneCurve):
    """Same lane pair, drawn directly on the warped bird's-eye canvas
    itself (no inverse transform) -- useful as a side-by-side diagnostic
    panel to sanity-check the bird's-eye extraction/fit independently of
    the inverse-warp math above."""
    h = warped_frame.shape[0]
    y0 = max(left.y_min, right.y_min)
    y1 = min(left.y_max, right.y_max)
    if y1 <= y0:
        y0, y1 = int(h * 0.3), h - 1
    ys = np.linspace(y0, y1, 40)
    left_pts = np.stack([left.x_at(ys), ys], axis=1).astype(np.int32)
    right_pts = np.stack([right.x_at(ys), ys], axis=1).astype(np.int32)
    frame = warped_frame.copy()
    return _draw_curve_pair(frame, left_pts, right_pts, left.reconstructed, right.reconstructed)


def draw_hud(frame, fps: float, confidence: float, steering_deg: float, valid: bool):
    lines = [
        f"FPS: {fps:.1f}",
        f"Lane confidence: {confidence * 100:.1f}%",
        f"Steering: {steering_deg:+.1f} deg" + ("" if valid else " (holding, no lane found)"),
    ]
    y = 30
    for line in lines:
        cv2.putText(frame, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0) if valid else (0, 0, 255), 2)
        y += 30
    return frame

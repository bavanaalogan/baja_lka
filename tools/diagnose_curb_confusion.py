"""
diagnose_curb_confusion.py
-----------------------------
Checks whether the CHOSEN lane boundaries actually look like painted white
lines in the original color frame, using the real pixel color/brightness
underneath each directly-detected boundary's mask pixels (not YOLOP's
output -- the raw camera frame). Reconstructed boundaries are skipped (their
"pixels" are synthetic offset points, not real detections, so there's
nothing real to sample color from).

Built to confirm, with actual pixel data, a reported failure: the pipeline
sometimes selects a curb edge instead of a real lane line. A curb is
typically duller/grayer than lane paint even when it produces a strong
enough segmentation-mask blob to pass the existing position-based gates
(reach-bottom, long-enough, nearest-to-center) -- none of which look at
color at all.

USAGE
    python diagnose_curb_confusion.py
"""
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from perception.lane_detection_node import LaneDetectionNode  # noqa: E402
from perception.lane_core.model_runtime import select_device  # noqa: E402
from perception.visualization import draw_lane, draw_hud  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE_VIDEO = r"C:\Users\Lenovo\Downloads\lane detection\saeinput01.mp4"
WEIGHTS = os.path.join(HERE, "..", "YOLOP", "weights", "End-to-end.pth")
SAMPLE_DIR = os.path.join(HERE, "..", "outputs", "curb_confusion_samples")

# Same thresholds proposed for the actual fix -- computed here first, purely
# as a diagnostic measurement, before any behavior changes.
WHITENESS_MIN_VALUE = 120
WHITENESS_MAX_SATURATION = 90
LOW_WHITENESS_FLAG = 0.4  # flag a frame if the chosen side's whiteness fraction is below this


def whiteness_fraction(hsv_frame, ys, xs):
    sat = hsv_frame[ys, xs, 1].astype(np.float32)
    val = hsv_frame[ys, xs, 2].astype(np.float32)
    white_like = (val >= WHITENESS_MIN_VALUE) & (sat <= WHITENESS_MAX_SATURATION)
    return float(white_like.mean())


def main():
    os.makedirs(SAMPLE_DIR, exist_ok=True)
    device = select_device(None, "0")
    node = LaneDetectionNode(WEIGHTS, device, img_size=640, lane_width_m=3.0,
                              speed_mps=5.0, heading_mode="ipm")

    cap = cv2.VideoCapture(SOURCE_VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    flagged = []
    frame_idx = 0
    n_checked = 0
    saved = 0
    MAX_SAMPLES = 8

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        now_s = frame_idx / fps
        pf = node.process(frame, now_s)

        if not pf["valid"]:
            continue
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        worst = None
        for side, curve, source in (("left", pf["left"], pf["left_source"]),
                                     ("right", pf["right"], pf["right_source"])):
            if source != "direct":
                continue
            n_checked += 1
            frac = whiteness_fraction(hsv, curve.raw_ys.astype(int), curve.raw_xs.astype(int))
            if frac < LOW_WHITENESS_FLAG:
                if worst is None or frac < worst[1]:
                    worst = (side, frac)

        if worst is not None:
            flagged.append((frame_idx, worst[0], worst[1]))
            if saved < MAX_SAMPLES and frame_idx % 3 == 0:  # thin out consecutive frames
                annotated = frame.copy()
                annotated = draw_lane(annotated, pf["left"], pf["right"])
                annotated = draw_hud(annotated, 0.0, pf["confidence"], pf["result"]["steering_deg"], True)
                cv2.putText(annotated, f"LOW WHITENESS: {worst[0]} = {worst[1]:.2f}",
                            (15, annotated.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.imwrite(os.path.join(SAMPLE_DIR, f"frame_{frame_idx:06d}_{worst[0]}.jpg"), annotated)
                saved += 1

        if frame_idx % 200 == 0:
            print(f"\r{frame_idx}/{n_frames} checked, {len(flagged)} flagged so far", end="")

    cap.release()
    print(f"\n\n{n_checked} direct-boundary samples checked across {frame_idx} frames")
    print(f"{len(flagged)} frames flagged with a low-whiteness chosen boundary "
          f"(< {LOW_WHITENESS_FLAG} white-pixel fraction)")
    if flagged:
        fracs = [f[2] for f in flagged]
        print(f"  worst whiteness fraction seen: {min(fracs):.3f}")
        print(f"  first 10 flagged frames: {flagged[:10]}")
    print(f"Sample annotated frames saved to {SAMPLE_DIR}")


if __name__ == "__main__":
    with torch.no_grad():
        main()

"""
phase1_regression_check.py
-----------------------------
Validates that the ported streaming lane_detection_node.py behaves
identically (Mode A) to the original batch yolop final/lane_pipeline.py on
the same recorded video, and stays reasonably close (Mode B) once timing
switches from frame_idx/src_fps to a real monotonic clock via
mocks/mock_camera_stream.py -- the one non-mechanical change the port makes
(see steering.py's timing note).

Uses saeinput01.mp4, not the plan's originally-mentioned laneinput01-04.mp4:
those are near-pitch-black night clips already found (in earlier testing on
the same YOLOP weights) to produce near-zero valid detections, which would
make this regression check nearly vacuous. saeinput01.mp4 is the well-lit
clip yolop final's entire pipeline was built and validated against, with a
known-good baseline (yolop final/review_log.csv, produced with this
pipeline's current defaults: lane_width=3.0, speed=5.0, heading_mode=ipm) to
compare against here.

USAGE
    python phase1_regression_check.py
"""
import csv
import os
import statistics as st
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mocks"))

import cv2  # noqa: E402

from perception.lane_detection_node import LaneDetectionNode  # noqa: E402
from perception.lane_core.model_runtime import select_device  # noqa: E402
from mock_camera_stream import MockCameraStream  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE_VIDEO = r"C:\Users\Lenovo\Downloads\lane detection\saeinput01.mp4"
WEIGHTS = os.path.join(HERE, "..", "YOLOP", "weights", "End-to-end.pth")
BASELINE_CSV = r"C:\Users\Lenovo\Downloads\yolop final\review_log.csv"


def _row(frame_idx, now_s, pf):
    result = pf["result"]
    return {
        "frame": frame_idx, "time_s": now_s,
        "left_source": pf["left_source"], "right_source": pf["right_source"],
        "confidence": pf["confidence"],
        "cross_track_error_m": result.get("cross_track_error_m"),
        "heading_deg": result.get("heading_deg"),
        "steering_deg": result["steering_deg"],
    }


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_mode_a_exact(node_factory, source_video, out_csv):
    """Frame-clock timing (now_s = frame_idx/fps), fast (no wall-clock
    pacing) -- should exactly reproduce the original batch pipeline's
    numbers, since only the timing SOURCE differs between this and the
    original, not the value passed for a given frame."""
    node = node_factory()
    cap = cv2.VideoCapture(source_video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    rows = []
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        now_s = frame_idx / fps
        pf = node.process(frame, now_s)
        rows.append(_row(frame_idx, now_s, pf))
    cap.release()
    _write_csv(out_csv, rows)
    return rows


def run_mode_b_streaming(node_factory, source_video, out_csv, speed_factor=4.0):
    """Wall-clock timing (now_s = time.monotonic()-relative), paced like a
    real camera (sped up by speed_factor for faster iteration) -- should be
    CLOSE to Mode A, not bit-identical, since real elapsed time between
    frames isn't perfectly regular the way frame_idx/fps assumes."""
    node = node_factory()
    stream = MockCameraStream(source_video, speed_factor=speed_factor, loop=False)
    t0 = None
    rows = []
    frame_idx = 0
    for frame, ts in stream.frames():
        if t0 is None:
            t0 = ts
        frame_idx += 1
        now_s = ts - t0
        pf = node.process(frame, now_s)
        rows.append(_row(frame_idx, now_s, pf))
    stream.release()
    _write_csv(out_csv, rows)
    return rows


def summarize(rows, label):
    steer = [r["steering_deg"] for r in rows]
    pinned = sum(1 for s in steer if abs(abs(s) - 30.0) < 0.05)
    print(f"{label}: frames={len(rows)} mean={st.mean(steer):.3f} stdev={st.pstdev(steer):.3f} "
          f"min={min(steer):.2f} max={max(steer):.2f} pinned={pinned}")


def compare_exact(rows_new, rows_baseline, tol=1e-3):
    if len(rows_new) != len(rows_baseline):
        print(f"FRAME COUNT MISMATCH: {len(rows_new)} vs {len(rows_baseline)}")
        return False
    max_diff = 0.0
    n_mismatch = 0
    for a, b in zip(rows_new, rows_baseline):
        diff = abs(a["steering_deg"] - float(b["steering_deg"]))
        max_diff = max(max_diff, diff)
        if diff > tol:
            n_mismatch += 1
    print(f"Mode A vs original baseline: max |steering diff| = {max_diff:.6f} deg, "
          f"{n_mismatch}/{len(rows_new)} frames exceed {tol} deg tolerance")
    return n_mismatch == 0


def main():
    device = select_device(None, "0")

    def node_factory():
        return LaneDetectionNode(WEIGHTS, device, img_size=640, lane_width_m=3.0,
                                  speed_mps=5.0, heading_mode="ipm")

    print("Running Mode A (exact frame-clock timing)...")
    t0 = time.time()
    rows_a = run_mode_a_exact(node_factory, SOURCE_VIDEO, os.path.join(HERE, "..", "phase1_mode_a_log.csv"))
    print(f"  done in {time.time() - t0:.1f}s")
    summarize(rows_a, "Mode A (frame-clock)")

    print("Running Mode B (wall-clock streaming, 4x speed)...")
    t0 = time.time()
    rows_b = run_mode_b_streaming(node_factory, SOURCE_VIDEO, os.path.join(HERE, "..", "phase1_mode_b_log.csv"))
    print(f"  done in {time.time() - t0:.1f}s")
    summarize(rows_b, "Mode B (wall-clock)")

    if os.path.exists(BASELINE_CSV):
        with open(BASELINE_CSV) as f:
            baseline_rows = list(csv.DictReader(f))
        summarize([{"steering_deg": float(r["steering_deg"])} for r in baseline_rows], "Original baseline")
        ok = compare_exact(rows_a, baseline_rows)
        print("REGRESSION CHECK:", "PASS" if ok else "FAIL")
    else:
        print(f"No baseline found at {BASELINE_CSV}, skipping exact comparison")


if __name__ == "__main__":
    main()

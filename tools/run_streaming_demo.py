"""
run_streaming_demo.py
------------------------
Runs the Phase 1 streaming pipeline (LaneDetectionNode driven by
mocks/mock_camera_stream.py, real-time paced -- i.e. simulating an actual
live camera feed, not batch-processing a file as fast as it can be decoded)
against a recorded video, and saves the annotated output video + a per-frame
CSV log. This is the visual/data deliverable of a run, as opposed to
tools/phase1_regression_check.py's numeric-equivalence validation.

USAGE
    python run_streaming_demo.py --source path/to/video.mp4 --output-dir ../outputs
"""
import argparse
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
from perception.visualization import draw_lane, draw_hud  # noqa: E402
from mock_camera_stream import MockCameraStream  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(HERE, "..", "YOLOP", "weights", "End-to-end.pth")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, help="input video path")
    ap.add_argument("--output-dir", default=os.path.join(HERE, "..", "outputs"))
    ap.add_argument("--run-name", default=None, help="defaults to the source video's basename")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--device", default="0")
    ap.add_argument("--img-size", type=int, default=640)
    ap.add_argument("--lane-width", type=float, default=3.0)
    ap.add_argument("--speed", type=float, default=5.0)
    ap.add_argument("--heading-mode", choices=["ipm", "raw", "normalized"], default="ipm")
    ap.add_argument("--speed-factor", type=float, default=1.0,
                     help="camera-stream pacing multiplier; 1.0 = real-time (a faithful "
                          "simulation of an actual live camera), >1 = sped up for quicker runs")
    opt = ap.parse_args()

    run_name = opt.run_name or os.path.splitext(os.path.basename(opt.source))[0]
    os.makedirs(opt.output_dir, exist_ok=True)
    out_video = os.path.join(opt.output_dir, f"{run_name}_streaming.mp4")
    out_csv = os.path.join(opt.output_dir, f"{run_name}_streaming_log.csv")

    device = select_device(None, opt.device)
    node = LaneDetectionNode(opt.weights, device, img_size=opt.img_size,
                              lane_width_m=opt.lane_width, speed_mps=opt.speed,
                              heading_mode=opt.heading_mode)

    stream = MockCameraStream(opt.source, speed_factor=opt.speed_factor, loop=False)
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"),
                              stream.fps, (stream.width, stream.height))

    csv_file = open(out_csv, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["frame", "time_s", "fps", "left_source", "right_source",
                          "confidence", "cross_track_error_m", "heading_deg", "steering_deg"])

    t0 = None
    fps_ema = None
    frame_idx = 0
    t_start = time.time()

    for frame, ts in stream.frames():
        if t0 is None:
            t0 = ts
        frame_idx += 1
        now_s = ts - t0
        t_proc0 = time.time()

        pf = node.process(frame, now_s)
        left, right = pf["left"], pf["right"]
        valid, result, confidence = pf["valid"], pf["result"], pf["confidence"]

        annotated = frame.copy()
        if valid:
            annotated = draw_lane(annotated, left, right)

        dt = time.time() - t_proc0
        inst_fps = 1.0 / dt if dt > 0 else 0.0
        fps_ema = inst_fps if fps_ema is None else 0.9 * fps_ema + 0.1 * inst_fps

        annotated = draw_hud(annotated, fps_ema, confidence, result["steering_deg"],
                              valid and result.get("valid", valid))
        writer.write(annotated)

        csv_writer.writerow([
            frame_idx, f"{now_s:.3f}", f"{fps_ema:.2f}",
            pf["left_source"], pf["right_source"], f"{confidence:.4f}",
            f"{result['cross_track_error_m']:.4f}" if result.get("cross_track_error_m") is not None else "",
            f"{result['heading_deg']:.4f}" if result.get("heading_deg") is not None else "",
            f"{result['steering_deg']:.4f}",
        ])

        if frame_idx % 50 == 0 or frame_idx == stream.frame_count:
            print(f"\rframe {frame_idx}/{stream.frame_count}  fps={fps_ema:.1f}  "
                  f"steering={result['steering_deg']:+.1f} deg  conf={confidence * 100:.0f}%", end="")

    stream.release()
    writer.release()
    csv_file.close()

    elapsed = time.time() - t_start
    print(f"\nDone: {frame_idx} frames in {elapsed:.1f}s wall-clock "
          f"(speed_factor={opt.speed_factor}) -> {out_video}")
    print(f"Log saved to {out_csv}")


if __name__ == "__main__":
    main()

"""
run_full_stack_demo.py
--------------------------
Runs the FULL architecture end to end against a recorded video via
mocks/mock_camera_stream.py (real-time paced, simulating an actual live
camera):

  perception (BirdEyeLaneDetectionNode -- YOLOP, IPM, boundary extraction,
  signal conditioning, Design-A ego-state bridging, Kalman tracking, Stanley
  + slew limiter, all already inside the node)
    -> reference generation (ReferenceGenerator: formalizes (e, psi_e))
    -> DBW actuator interface (ActuatorInterface: second rate limit,
       angle/torque mode, command watchdog)
    -> safety monitor (SafetyMonitor: plausibility/health/engagement)

Saves the same side-by-side annotated video as run_birdeye_demo.py, plus an
ENGAGED/DISENGAGED + fault-list overlay, and a per-frame CSV log with every
stage's output -- so engagement/disengagement behavior can be verified
against real per-frame data, not just eyeballed.

USAGE
    python run_full_stack_demo.py --source path/to/video.mp4 --output-dir ../outputs
"""
import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mocks"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from perception.lane_detection_node_birdeye import BirdEyeLaneDetectionNode  # noqa: E402
from perception.lane_core.model_runtime import select_device  # noqa: E402
from perception.visualization import draw_birdeye_lane_on_frame, draw_birdeye_lane_on_warped, draw_hud  # noqa: E402
from reference.reference_generator import ReferenceGenerator  # noqa: E402
from actuator.dbw_interface import ActuatorInterface, CommandMode  # noqa: E402
from safety.safety_monitor import SafetyMonitor  # noqa: E402
from mock_camera_stream import MockCameraStream  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(HERE, "..", "YOLOP", "weights", "End-to-end.pth")


def draw_safety_overlay(frame, safety_state, commanded_value, mode):
    color = (0, 200, 0) if safety_state.engaged else (0, 0, 220)
    label = "ENGAGED" if safety_state.engaged else "DISENGAGED"
    cv2.putText(frame, f"{label}  cmd={commanded_value:+.2f} ({mode})", (10, frame.shape[0] - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    if safety_state.faults:
        cv2.putText(frame, "faults: " + ",".join(safety_state.faults), (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 1)
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True)
    ap.add_argument("--output-dir", default=os.path.join(HERE, "..", "outputs"))
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--device", default="0")
    ap.add_argument("--img-size", type=int, default=640)
    ap.add_argument("--lane-width", type=float, default=3.0)
    ap.add_argument("--speed", type=float, default=5.0)
    ap.add_argument("--speed-factor", type=float, default=1.0)
    ap.add_argument("--mode", choices=["angle", "torque"], default="angle")
    ap.add_argument("--max-frames", type=int, default=None)
    opt = ap.parse_args()

    run_name = opt.run_name or (os.path.splitext(os.path.basename(opt.source))[0] + "_fullstack")
    os.makedirs(opt.output_dir, exist_ok=True)
    out_video = os.path.join(opt.output_dir, f"{run_name}.mp4")
    out_csv = os.path.join(opt.output_dir, f"{run_name}_log.csv")

    device = select_device(None, opt.device)
    node = BirdEyeLaneDetectionNode(opt.weights, device, img_size=opt.img_size,
                                     lane_width_m=opt.lane_width, speed_mps=opt.speed)
    refgen = ReferenceGenerator()
    actuator = ActuatorInterface(mode=CommandMode(opt.mode))
    safety = SafetyMonitor()

    stream = MockCameraStream(opt.source, speed_factor=opt.speed_factor, loop=False)
    warped_w, warped_h = 400, 600
    persp_display_w = int(stream.width * (warped_h / stream.height))
    grid_w, grid_h = persp_display_w + warped_w, warped_h
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), stream.fps, (grid_w, grid_h))

    csv_file = open(out_csv, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["frame", "time_s", "fps", "confidence",
                          "cross_track_error_m", "heading_deg", "steering_deg",
                          "ref_initialized", "ref_stale", "ref_rejected_this_tick",
                          "commanded_value", "command_mode", "actuator_success",
                          "engaged", "faults"])

    t0 = None
    fps_ema = None
    frame_idx = 0
    engaged_count = 0
    t_start = time.time()

    for frame, ts in stream.frames():
        if t0 is None:
            t0 = ts
        frame_idx += 1
        now_s = ts - t0
        t_proc0 = time.time()

        pf = node.process(frame, now_s)
        ref = refgen.update(pf)
        act_result = actuator.send(pf["steering_deg"], now_s)
        safety_state = safety.evaluate(ref, pf["steering_deg"], opt.speed, actuator, now_s)
        if safety_state.engaged:
            engaged_count += 1

        persp = frame.copy()
        if pf["valid"]:
            persp = draw_birdeye_lane_on_frame(persp, pf["left"], pf["right"], node.ipm_M_inv)

        dt = time.time() - t_proc0
        inst_fps = 1.0 / dt if dt > 0 else 0.0
        fps_ema = inst_fps if fps_ema is None else 0.9 * fps_ema + 0.1 * inst_fps
        persp = draw_hud(persp, fps_ema, pf["confidence"], pf["steering_deg"], pf["valid"])
        persp = draw_safety_overlay(persp, safety_state, act_result["commanded_value"], act_result["mode"])
        persp = cv2.resize(persp, (persp_display_w, warped_h))

        warped_view = pf["warped_frame"].copy()
        if pf["valid"]:
            warped_view = draw_birdeye_lane_on_warped(warped_view, pf["left"], pf["right"])

        grid = np.hstack([persp, warped_view])
        writer.write(grid)

        csv_writer.writerow([
            frame_idx, f"{now_s:.3f}", f"{fps_ema:.2f}", f"{pf['confidence']:.4f}",
            f"{ref.cross_track_error_m:.4f}", f"{ref.heading_error_deg:.4f}", f"{pf['steering_deg']:.4f}",
            ref.initialized, ref.stale, ref.rejected_this_tick,
            f"{act_result['commanded_value']:.4f}", act_result["mode"], act_result["success"],
            safety_state.engaged, "|".join(safety_state.faults),
        ])

        if frame_idx % 50 == 0 or frame_idx == stream.frame_count:
            print(f"\rframe {frame_idx}/{stream.frame_count}  fps={fps_ema:.1f}  "
                  f"steering={pf['steering_deg']:+.1f} deg  "
                  f"{'ENGAGED' if safety_state.engaged else 'DISENGAGED'}", end="")
        if opt.max_frames is not None and frame_idx >= opt.max_frames:
            break

    stream.release()
    writer.release()
    csv_file.close()

    elapsed = time.time() - t_start
    print(f"\nDone: {frame_idx} frames in {elapsed:.1f}s wall-clock "
          f"(speed_factor={opt.speed_factor}) -> {out_video}")
    print(f"Engaged {engaged_count}/{frame_idx} frames ({100.0 * engaged_count / frame_idx:.1f}%)")
    print(f"Log saved to {out_csv}")


if __name__ == "__main__":
    main()

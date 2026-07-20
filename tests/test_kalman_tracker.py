"""
test_kalman_tracker.py
-------------------------
Basic correctness checks for LaneKalmanTracker: does it converge towards a
noisy-but-constant measurement, does it extrapolate sensibly through a gap
in measurements, and does it stay well-behaved (no NaNs/blow-ups) under a
realistic sequence.

USAGE
    python test_kalman_tracker.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from perception.lane_core.kalman_tracker import LaneKalmanTracker  # noqa: E402


def test_converges_to_constant_measurement():
    tracker = LaneKalmanTracker()
    rng = np.random.default_rng(0)
    true_cte, true_heading = 0.5, 3.0
    now = 0.0
    for _ in range(60):
        now += 1.0 / 30.0
        z_cte = true_cte + rng.normal(0, 0.05)
        z_heading = true_heading + rng.normal(0, 1.0)
        result = tracker.step(z_cte, z_heading, now)
    assert abs(result["cte_m"] - true_cte) < 0.1, result
    assert abs(result["heading_deg"] - true_heading) < 2.0, result
    print("PASS: converges to constant measurement", result)


def test_extrapolates_through_gap():
    tracker = LaneKalmanTracker()
    now = 0.0
    # Feed a steadily-changing heading (nonzero heading_rate) so the filter
    # has a real rate to extrapolate with.
    true_cte = 0.0
    heading = 0.0
    heading_rate_dps = 10.0
    for _ in range(30):
        now += 1.0 / 30.0
        heading += heading_rate_dps / 30.0
        tracker.step(true_cte, heading, now)

    last_heading_seen = heading
    # Now simulate a 5-frame dropout (no detection): the filter should keep
    # advancing heading in the same direction using its tracked rate,
    # rather than freezing at last_heading_seen.
    for _ in range(5):
        now += 1.0 / 30.0
        result = tracker.step(None, None, now)

    assert result["heading_deg"] > last_heading_seen, \
        f"expected continued extrapolation past {last_heading_seen}, got {result['heading_deg']}"
    print("PASS: extrapolates through gap using tracked rate", result)


def test_tracks_realistic_changing_heading_without_excessive_lag():
    """Caught a real tuning bug during development: with the first-guess
    noise parameters, the filter lagged the true heading by 10+ degrees
    for over a second on a realistic changing signal -- technically
    'smooth' but useless for steering. This test pins down a concrete
    responsiveness bound so that regression can't silently creep back in.
    Compares against the OLD system's exponential-smoothing responsiveness
    (alpha=0.3, ~90% settling in ~6-7 frames) as the bar to match or beat.
    """
    tracker = LaneKalmanTracker()
    now = 0.0
    dt = 1.0 / 60.0
    # Settle at heading=0 first.
    for _ in range(30):
        now += dt
        tracker.step(0.0, 0.0, now)

    # Step change to heading=20deg, held constant -- a step-response test.
    target = 20.0
    frames_to_90pct = None
    for i in range(60):
        now += dt
        result = tracker.step(0.0, target, now)
        if frames_to_90pct is None and abs(result["heading_deg"] - target) <= 0.1 * abs(target):
            frames_to_90pct = i + 1

    assert frames_to_90pct is not None, "filter never converged to within 90% of the step"
    assert frames_to_90pct <= 8, \
        f"filter took {frames_to_90pct} frames to reach 90% of a step change -- too slow " \
        f"(old exponential smoother reached ~90% in ~6-7 frames)"
    print(f"PASS: step-response reaches 90% of target in {frames_to_90pct} frames (<=8 required)")


def test_imu_heading_rate_overrides_blind_prediction():
    """Design A's dead-reckoning bridge: when a real gyro yaw-rate is fed
    into step() during a dropout, the filter should extrapolate on THAT
    rate instead of whatever (possibly stale/wrong) rate it last tracked
    from vision. Constructs a case where the two disagree sharply so the
    override is unambiguous."""
    tracker = LaneKalmanTracker()
    now = 0.0
    # Track a heading that isn't changing (heading_rate settles near 0).
    for _ in range(30):
        now += 1.0 / 30.0
        tracker.step(0.0, 5.0, now)

    # Camera drops out for 10 frames; a real IMU reports a strong, steady
    # 20 deg/s turn the vision-derived rate never saw.
    for _ in range(10):
        now += 1.0 / 30.0
        result = tracker.step(None, None, now, imu_heading_rate_dps=20.0)

    # Vision-only extrapolation (near-zero tracked rate) would have left
    # heading close to 5.0; the IMU-driven bridge should have advanced it
    # substantially in the commanded direction instead.
    assert result["heading_deg"] > 5.0 + 20.0 * (10 / 30.0) * 0.5, result
    print("PASS: imu_heading_rate_dps overrides blind prediction", result)


def test_no_nan_blowup_under_noise():
    tracker = LaneKalmanTracker()
    rng = np.random.default_rng(1)
    now = 0.0
    for i in range(500):
        now += 1.0 / 60.0
        if i % 37 == 0:  # occasional dropout
            tracker.step(None, None, now)
            continue
        z_cte = 0.3 * np.sin(i / 50.0) + rng.normal(0, 0.2)
        z_heading = 15 * np.sin(i / 80.0) + rng.normal(0, 5.0)
        result = tracker.step(z_cte, z_heading, now)
        assert np.isfinite(result["cte_m"]) and np.isfinite(result["heading_deg"]), result
    print("PASS: stays finite/stable over 500 noisy steps with dropouts")


if __name__ == "__main__":
    test_converges_to_constant_measurement()
    test_extrapolates_through_gap()
    test_tracks_realistic_changing_heading_without_excessive_lag()
    test_imu_heading_rate_overrides_blind_prediction()
    test_no_nan_blowup_under_noise()
    print("\nAll Kalman tracker tests passed.")

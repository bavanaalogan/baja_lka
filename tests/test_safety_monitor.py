"""
test_safety_monitor.py
--------------------------
USAGE
    python test_safety_monitor.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from actuator.dbw_interface import ActuatorInterface  # noqa: E402
from reference.reference_generator import ReferenceState  # noqa: E402
from safety.safety_monitor import SafetyMonitor, ENGAGE_HOLD_TICKS  # noqa: E402


def _good_reference():
    return ReferenceState(cross_track_error_m=0.05, heading_error_deg=1.0,
                           initialized=True, stale=False, rejected_this_tick=False, confidence=0.8)


def _healthy_actuator(now_s):
    ai = ActuatorInterface()
    ai.send(0.0, now_s)
    return ai


def test_requires_consecutive_good_ticks_before_engaging():
    monitor = SafetyMonitor()
    ai = _healthy_actuator(0.0)
    now = 0.0
    last = None
    for i in range(ENGAGE_HOLD_TICKS):
        now += 1.0 / 30.0
        ai.send(0.0, now)
        last = monitor.evaluate(_good_reference(), 0.0, 5.0, ai, now)
        if i < ENGAGE_HOLD_TICKS - 1:
            assert not last.engaged, (i, last)
    assert last.engaged, last
    print("PASS: engages only after ENGAGE_HOLD_TICKS consecutive good ticks")


def test_stale_perception_disengages_immediately():
    monitor = SafetyMonitor()
    ai = _healthy_actuator(0.0)
    now = 0.0
    for i in range(ENGAGE_HOLD_TICKS):
        now += 1.0 / 30.0
        ai.send(0.0, now)
        monitor.evaluate(_good_reference(), 0.0, 5.0, ai, now)

    now += 1.0 / 30.0
    ai.send(0.0, now)
    stale_ref = ReferenceState(cross_track_error_m=0.05, heading_error_deg=1.0,
                                initialized=True, stale=True, rejected_this_tick=True, confidence=0.8)
    result = monitor.evaluate(stale_ref, 0.0, 5.0, ai, now)
    assert not result.engaged and "perception_stale" in result.faults, result
    print("PASS: stale perception immediately disengages (no hold-ticks grace)")


def test_speed_out_of_band_disengages():
    monitor = SafetyMonitor()
    ai = _healthy_actuator(0.0)
    result = monitor.evaluate(_good_reference(), 0.0, 50.0, ai, 0.0)
    assert not result.engaged and "speed_out_of_engage_band" in result.faults, result
    print("PASS: speed outside the engage band disengages")


def test_low_confidence_disengages():
    monitor = SafetyMonitor()
    ai = _healthy_actuator(0.0)
    low_conf_ref = ReferenceState(cross_track_error_m=0.05, heading_error_deg=1.0,
                                   initialized=True, stale=False, rejected_this_tick=False, confidence=0.01)
    result = monitor.evaluate(low_conf_ref, 0.0, 5.0, ai, 0.0)
    assert not result.engaged and "low_confidence" in result.faults, result
    print("PASS: low confidence disengages")


def test_driver_override_disengages():
    monitor = SafetyMonitor()
    ai = _healthy_actuator(0.0)
    result = monitor.evaluate(_good_reference(), 0.0, 5.0, ai, 0.0, driver_override=True)
    assert not result.engaged and "driver_override" in result.faults, result
    print("PASS: driver override disengages")


def test_actuator_watchdog_disengages():
    monitor = SafetyMonitor()
    ai = ActuatorInterface()  # never sent a command -- watchdog starts tripped
    result = monitor.evaluate(_good_reference(), 0.0, 5.0, ai, 0.0)
    assert not result.engaged and "actuator_command_watchdog" in result.faults, result
    print("PASS: an untripped-never-sent actuator watchdog disengages")


def test_plausibility_check_skipped_without_real_yaw_rate():
    """No real IMU is attached on this dev machine -- the plausibility
    check must not fabricate a fault against a yaw rate that was never
    actually measured."""
    monitor = SafetyMonitor()
    ai = _healthy_actuator(0.0)
    result = monitor.evaluate(_good_reference(), 25.0, 5.0, ai, 0.0, measured_yaw_rate_dps=None)
    assert "implausible_command_vs_kinematics" not in result.faults, result
    print("PASS: plausibility check is skipped when no real yaw-rate reading exists")


def test_plausibility_check_flags_mismatched_command():
    monitor = SafetyMonitor()
    ai = _healthy_actuator(0.0)
    # Large commanded angle at speed, but the (simulated real) IMU reports
    # ~zero yaw rate -- kinematically inconsistent.
    result = monitor.evaluate(_good_reference(), 25.0, 5.0, ai, 0.0, measured_yaw_rate_dps=0.0)
    assert not result.engaged and "implausible_command_vs_kinematics" in result.faults, result
    print("PASS: plausibility check flags a command inconsistent with measured yaw rate")


if __name__ == "__main__":
    test_requires_consecutive_good_ticks_before_engaging()
    test_stale_perception_disengages_immediately()
    test_speed_out_of_band_disengages()
    test_low_confidence_disengages()
    test_driver_override_disengages()
    test_actuator_watchdog_disengages()
    test_plausibility_check_skipped_without_real_yaw_rate()
    test_plausibility_check_flags_mismatched_command()
    print("\nAll safety monitor tests passed.")

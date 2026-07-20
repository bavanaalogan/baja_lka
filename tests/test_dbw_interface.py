"""
test_dbw_interface.py
-------------------------
USAGE
    python test_dbw_interface.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from actuator.dbw_interface import ActuatorInterface, CommandMode, COMMAND_TIMEOUT_S  # noqa: E402


def test_angle_mode_passes_value_through():
    ai = ActuatorInterface(mode=CommandMode.ANGLE)
    result = ai.send(5.0, 0.0)
    assert result["success"] and result["mode"] == "angle"
    assert abs(result["commanded_value"] - 5.0) < 1e-6, result
    print("PASS: angle mode passes the (rate-limited) value through unscaled")


def test_torque_mode_scales_value():
    ai = ActuatorInterface(mode=CommandMode.TORQUE)
    result = ai.send(5.0, 0.0)
    assert result["success"] and result["mode"] == "torque"
    assert result["commanded_value"] != 5.0, result
    print("PASS: torque mode applies the placeholder angle->torque scaling")


def test_actuator_level_rate_limiting_caps_a_huge_jump():
    ai = ActuatorInterface(mode=CommandMode.ANGLE)
    ai.send(0.0, 0.0)
    result = ai.send(1000.0, 1.0 / 30.0)  # a huge, physically-implausible jump
    assert result["commanded_value"] < 1000.0, result
    print("PASS: actuator-level rate limiter caps an implausible jump", result["commanded_value"])


def test_watchdog_trips_after_timeout():
    ai = ActuatorInterface()
    ai.send(0.0, 0.0)
    assert not ai.is_watchdog_tripped(0.0)
    assert ai.is_watchdog_tripped(COMMAND_TIMEOUT_S + 0.1)
    print("PASS: watchdog trips once COMMAND_TIMEOUT_S has passed since the last send")


def test_watchdog_tripped_before_any_send():
    ai = ActuatorInterface()
    assert ai.is_watchdog_tripped(0.0)
    print("PASS: watchdog starts tripped before any command has ever been sent")


if __name__ == "__main__":
    test_angle_mode_passes_value_through()
    test_torque_mode_scales_value()
    test_actuator_level_rate_limiting_caps_a_huge_jump()
    test_watchdog_trips_after_timeout()
    test_watchdog_tripped_before_any_send()
    print("\nAll DBW interface tests passed.")

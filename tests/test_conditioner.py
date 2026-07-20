"""
test_conditioner.py
-----------------------
USAGE
    python test_conditioner.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from signal_conditioning.conditioner import SignalConditioner  # noqa: E402


def test_accepts_plausible_sequence():
    c = SignalConditioner()
    now = 0.0
    for cte in (0.1, 0.12, 0.11, 0.13):
        now += 1.0 / 30.0
        result = c.check(cte, 2.0, confidence=0.8, valid=True, now_s=now)
        assert result["accept"], result
    print("PASS: accepts a plausible slowly-varying sequence")


def test_rejects_low_confidence():
    c = SignalConditioner()
    result = c.check(0.1, 2.0, confidence=0.01, valid=True, now_s=0.0)
    assert not result["accept"] and result["reason"] == "low_confidence", result
    print("PASS: rejects low-confidence frame")


def test_rejects_invalid():
    c = SignalConditioner()
    result = c.check(None, None, confidence=0.0, valid=False, now_s=0.0)
    assert not result["accept"] and result["reason"] == "invalid", result
    print("PASS: rejects invalid (no detection) frame")


def test_rejects_implausible_cte_jump():
    c = SignalConditioner()
    now = 0.0
    result = c.check(0.1, 2.0, confidence=0.8, valid=True, now_s=now)
    assert result["accept"], result
    now += 1.0 / 30.0
    result = c.check(50.0, 2.0, confidence=0.8, valid=True, now_s=now)
    assert not result["accept"] and result["reason"] == "implausible_cte_jump", result
    print("PASS: rejects a physically-implausible cte jump")


def test_rejected_frame_does_not_update_baseline():
    """A rejected frame must not become the new baseline -- otherwise a
    single garbage frame could 'ratchet' acceptance toward more garbage."""
    c = SignalConditioner()
    now = 0.0
    c.check(0.1, 2.0, confidence=0.8, valid=True, now_s=now)
    now += 1.0 / 30.0
    rejected = c.check(50.0, 2.0, confidence=0.8, valid=True, now_s=now)
    assert not rejected["accept"]
    now += 1.0 / 30.0
    # Back near the original baseline -- should be accepted again, proving
    # the rejected 50.0 frame never became the comparison baseline.
    result = c.check(0.14, 2.0, confidence=0.8, valid=True, now_s=now)
    assert result["accept"], result
    print("PASS: a rejected frame does not become the new baseline")


if __name__ == "__main__":
    test_accepts_plausible_sequence()
    test_rejects_low_confidence()
    test_rejects_invalid()
    test_rejects_implausible_cte_jump()
    test_rejected_frame_does_not_update_baseline()
    print("\nAll signal conditioner tests passed.")

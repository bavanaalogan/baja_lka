"""
imu_source.py
---------------
Pluggable IMU/GPS abstraction for ego-state estimation. No real IMU/GPS
hardware is attached to this dev machine, so `NullIMUSource` is what's
actually active everywhere in this project right now -- it always reports
"no reading," letting Design A's dead-reckoning bridge (see
ego_state_estimator.py) gracefully degrade to vision-only extrapolation,
exactly as it already behaves today.

`SerialImuSource` is real, Jetson-ready code for a serial-attached IMU
(adapting the same interface/pattern used for the Arduino UART link
elsewhere in this project), but it is UNTESTED against actual hardware --
wire format, baud rate, and axis sign convention all need bench
verification before this feeds a real vehicle.
"""
import logging
import threading
import time
from abc import ABC, abstractmethod
from typing import Optional

logger = logging.getLogger(__name__)


class ImuSource(ABC):
    @abstractmethod
    def read_yaw_rate_dps(self) -> Optional[float]:
        """Latest gyro yaw-rate in degrees/second, or None if no fresh
        reading is available (no hardware, port not open, or stale)."""
        raise NotImplementedError

    @abstractmethod
    def read_speed_mps(self) -> Optional[float]:
        """Latest fused/wheel speed in meters/second, or None if
        unavailable. Design A only ever uses this for the Stanley law's `v`
        term and for scaling the dead-reckoning bridge -- never for global
        position."""
        raise NotImplementedError


class NullImuSource(ImuSource):
    """Active on this dev machine (no IMU/GPS hardware attached). Logs the
    fallback once so it's visible in a run's output, then stays silent."""

    def __init__(self):
        self._warned = False

    def _warn_once(self):
        if not self._warned:
            logger.warning("NullImuSource active: no IMU/GPS attached -- ego state estimation "
                            "runs on vision-only extrapolation (ego_state_estimator.py).")
            self._warned = True

    def read_yaw_rate_dps(self) -> Optional[float]:
        self._warn_once()
        return None

    def read_speed_mps(self) -> Optional[float]:
        self._warn_once()
        return None


class SerialImuSource(ImuSource):
    """
    Real hardware path: expects ASCII lines "GYRO_Z:<deg_per_sec>\n" and
    "SPEED:<m_per_sec>\n" over a serial port. Runs a background reader
    thread so a slow/blocked port never stalls the perception loop; a
    reading older than `stale_after_s` is treated as unavailable, same
    graceful-degradation contract as NullImuSource.

    UNVERIFIED: line format, baud rate, and sign convention are
    placeholders -- confirm on a bench before trusting this on a vehicle.
    """

    def __init__(self, port: str, baud: int = 115200, stale_after_s: float = 0.2):
        import serial  # pyserial; imported lazily so this module still
        # imports cleanly on a machine (like this one) without pyserial or
        # a real serial port attached.

        self._ser = serial.Serial(port, baud, timeout=0.05)
        self._stale_after_s = stale_after_s
        self._lock = threading.Lock()
        self._last_yaw_rate: Optional[float] = None
        self._last_speed: Optional[float] = None
        self._last_yaw_time: float = 0.0
        self._last_speed_time: float = 0.0
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop:
            try:
                line = self._ser.readline().decode("ascii", errors="ignore").strip()
            except Exception:
                continue
            now = time.monotonic()
            if line.startswith("GYRO_Z:"):
                try:
                    with self._lock:
                        self._last_yaw_rate = float(line.split(":", 1)[1])
                        self._last_yaw_time = now
                except ValueError:
                    continue
            elif line.startswith("SPEED:"):
                try:
                    with self._lock:
                        self._last_speed = float(line.split(":", 1)[1])
                        self._last_speed_time = now
                except ValueError:
                    continue

    def read_yaw_rate_dps(self) -> Optional[float]:
        with self._lock:
            if self._last_yaw_rate is None or time.monotonic() - self._last_yaw_time > self._stale_after_s:
                return None
            return self._last_yaw_rate

    def read_speed_mps(self) -> Optional[float]:
        with self._lock:
            if self._last_speed is None or time.monotonic() - self._last_speed_time > self._stale_after_s:
                return None
            return self._last_speed

    def close(self):
        self._stop = True
        self._thread.join(timeout=1.0)
        self._ser.close()

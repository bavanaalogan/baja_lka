"""
mock_camera_stream.py
------------------------
Replays a recorded video file as if it were a live camera feed: paces frame
delivery to the source's own frame rate (optionally sped up for faster
iteration) instead of yielding frames as fast as they can be decoded. This
lets streaming lane-detection code be exercised exactly as it would against
a real camera, without needing camera hardware.

No hardware/dependency assumptions beyond OpenCV -- this is meant to be a
drop-in stand-in for a real camera node's frame source during development,
not a permanent part of the runtime.
"""
import time

import cv2


class MockCameraStream:
    def __init__(self, video_path: str, speed_factor: float = 1.0, loop: bool = False):
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise SystemExit(f"Could not open source video: {video_path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.speed_factor = speed_factor
        self.loop = loop
        self._frame_interval = 1.0 / (self.fps * speed_factor)
        self._next_due = None

    def frames(self):
        """Yields (frame_bgr, monotonic_timestamp_s) pairs, paced to real
        (wall-clock) time -- not "as fast as the file can be decoded"."""
        while True:
            ok, frame = self.cap.read()
            if not ok:
                if self.loop:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self._next_due = None
                    continue
                return
            now = time.monotonic()
            if self._next_due is not None and now < self._next_due:
                time.sleep(self._next_due - now)
            self._next_due = time.monotonic() + self._frame_interval
            yield frame, time.monotonic()

    def release(self):
        self.cap.release()

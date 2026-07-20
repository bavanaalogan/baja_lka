"""
adaptive_enhancement.py
--------------------------
Gamma + CLAHE brightness/contrast lift, applied ONLY to frames measured as
dark (mean pixel value below a threshold) -- well-lit frames pass through
untouched. This is a genuine photo-domain transform (brightness/contrast),
not a binarization, so it stays close enough to what YOLOP was trained on
to be safe to feed the model, unlike thresholding the image down to "white
lines only" (see color_filter.py's docstring for why that idea was
rejected as network input).

A prior attempt at exactly this kind of enhancement (a related project's
--enhance-low-light flag) found it only marginally recovers detections on
genuinely near-black footage -- a real but partial mitigation, not a fix
for severe low light. Kept here for the more common case of merely dim
(not pitch-black) frames.
"""
import numpy as np
import cv2

ENHANCE_MEAN_THRESHOLD = 60.0  # only enhance frames darker than this (0-255)
ENHANCE_GAMMA = 2.2
ENHANCE_CLIP_LIMIT = 3.0
ENHANCE_TILE_GRID = (8, 8)


def enhance_if_dark(frame_bgr: np.ndarray, mean_threshold: float = ENHANCE_MEAN_THRESHOLD,
                     gamma: float = ENHANCE_GAMMA) -> np.ndarray:
    if frame_bgr.mean() >= mean_threshold:
        return frame_bgr
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    inv_gamma = 1.0 / gamma
    lut = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype="uint8")
    l = cv2.LUT(l, lut)
    clahe = cv2.createCLAHE(clipLimit=ENHANCE_CLIP_LIMIT, tileGridSize=ENHANCE_TILE_GRID)
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

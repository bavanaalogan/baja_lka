"""
boundary_extraction.py
------------------------
Mask -> left/right boundary point clouds, ported from
yolop final/lane_pipeline.py unchanged (same math, same thresholds, same
three-revision history documented below -- kept because it explains why the
gates are cascaded rather than a single simpler filter).
"""
import numpy as np
import cv2

from perception.lane_core.color_filter import frame_to_hsv, whiteness_fraction, MIN_WHITE_FRACTION

MIN_BLOB_AREA = 120         # connected-component pixel-area floor (denoise)
MIN_BOTTOM_REACH_FRAC = 0.35  # a blob must reach at least this far down the frame
                              # to be considered a real, currently-relevant boundary
BOTTOM_ANCHOR_ROWS = 15       # average over this many of a blob's own lowest rows
MIN_ROW_SPAN_FRAC = 0.20      # a blob must span at least this fraction of the frame
                              # height to count as a real line rather than a fragment


def split_left_right(mask: np.ndarray, confidence_map: np.ndarray, frame_width: int,
                      frame_height: int, frame_bgr: np.ndarray, return_debug: bool = False):
    """
    Connected-component the lane-line mask, then select the boundary the
    vehicle is actually driving between: the single component NEAREST
    vehicle-center on the left, and the single component NEAREST
    vehicle-center on the right. Everything else is discarded, regardless
    of size or position -- a further-out curb edge, an adjacent lane's
    marking, a stray blob.

    "Vehicle center" is taken to be the image's own horizontal center,
    assuming the camera is mounted on the vehicle's centerline (no
    calibrated camera/vehicle offset is available).

    Position is measured at each blob's OWN LOWEST rows (nearest the
    vehicle), not its whole-blob average centroid, and candidates are
    filtered through four cascading quality gates before the nearest-to-
    center choice is made, each one falling back to the next only if it
    would otherwise leave nothing to choose from:
      1. reaches near the bottom of frame (MIN_BOTTOM_REACH_FRAC) -- a
         long boundary line's average centroid is pulled towards the
         vanishing point by its far-away end, so comparing whole-blob
         centroids to frame-center let a short, irrelevant fragment near
         the horizon (where perspective already crowds everything towards
         center) win over the real, full-length line. Position and
         filtering are both done at "near the vehicle" instead.
      2. spans at least MIN_ROW_SPAN_FRAC of the frame height -- reaching
         the bottom isn't enough on its own: a short noise fragment (or a
         short near-field piece of a line that's fragmented mid-curve)
         that happens to sit near-center would otherwise still win by
         proximity alone over a longer, more reliably-segmented candidate
         further from center. Requiring real length as well as proximity
         is the fix for reported curb-overshoot during curves: it stops a
         short/spurious near-center detection from outranking the actual,
         longer boundary line.
      3. looks like painted white/light-colored line in the ORIGINAL color
         frame (MIN_WHITE_FRACTION, see color_filter.py) -- gates 1-2 are
         purely positional and don't look at color at all, so a strong-
         enough edge in the segmentation mask (a bare-asphalt/dirt-shoulder
         edge, a curb) can satisfy both and still get chosen even though
         it isn't painted. Confirmed with an actual pixel-color scan
         (diagnose_curb_confusion.py) before this gate was added, not just
         suspected.

    This is the fourth revision of this function: the first picked the two
    EXTREME (leftmost/rightmost) whole-blob centroids; the second switched
    to nearest-to-center whole-blob centroids, which fixed a curb being
    grabbed as a boundary in a straight scene but still overshot to it in
    curves; the third added the length gate above, which fixed that but
    still let a long, near, non-painted edge (a dirt-shoulder line, in the
    confirmed case) win when no real line was competing with it at that
    moment.

    return_debug=True additionally returns a dict with the connected-
    component `labels` array and per-blob bookkeeping (kept/discarded,
    chosen side), for diagnostic visualization tools -- kept behind a flag
    so the normal call site pays nothing extra.
    """
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    center_x = frame_width / 2.0
    min_y_max = frame_height * (1.0 - MIN_BOTTOM_REACH_FRAC)
    min_row_span = frame_height * MIN_ROW_SPAN_FRAC
    hsv = frame_to_hsv(frame_bgr)
    candidates = []
    debug = {"labels": labels, "blobs": [], "chosen_left": None, "chosen_right": None} if return_debug else None

    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        kept = area >= MIN_BLOB_AREA
        if return_debug:
            debug["blobs"].append({
                "label": i, "centroid_x": float(centroids[i][0]), "area": area, "kept": kept,
                "bbox": (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                         int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])),
            })
        if not kept:
            continue
        ys, xs = np.where(labels == i)
        y_min, y_max = ys.min(), ys.max()
        reaches_bottom = y_max >= min_y_max
        long_enough = (y_max - y_min) >= min_row_span
        white_enough = whiteness_fraction(hsv, ys, xs) >= MIN_WHITE_FRACTION
        near_rows = ys >= (y_max - BOTTOM_ANCHOR_ROWS)
        bottom_x = float(xs[near_rows].mean())
        candidates.append((bottom_x, ys, xs, confidence_map[ys, xs], i, reaches_bottom, long_enough, white_enough))

    empty = (np.array([]), np.array([]), np.array([]))

    def finish(left_res, right_res):
        return (left_res, right_res, debug) if return_debug else (left_res, right_res)

    if not candidates:
        return finish(empty, empty)

    def select(cands, pick_extreme):
        # Cascade through quality tiers, each a strict subset of the last;
        # only fall back to a looser tier if the stricter one is empty for
        # this side, so a real long/near/white candidate always wins when
        # one exists, and a degraded pick only happens when nothing better
        # is available at all.
        for tier in ([c for c in cands if c[5] and c[6] and c[7]],  # reach+long+white
                     [c for c in cands if c[5] and c[6]],            # reach+long, any color
                     [c for c in cands if c[5]],                     # reaches bottom, any length/color
                     cands):                                          # anything kept
            if tier:
                return pick_extreme(tier, key=lambda c: c[0])
        return None

    left_pick = select([c for c in candidates if c[0] < center_x], max)   # nearest center from the left
    right_pick = select([c for c in candidates if c[0] >= center_x], min)  # nearest center from the right

    left_res = empty
    if left_pick is not None:
        _, ys, xs, conf, lbl, _, _, _ = left_pick
        left_res = (ys, xs, conf)
        if return_debug:
            debug["chosen_left"] = lbl

    right_res = empty
    if right_pick is not None:
        _, ys, xs, conf, lbl, _, _, _ = right_pick
        right_res = (ys, xs, conf)
        if return_debug:
            debug["chosen_right"] = lbl

    return finish(left_res, right_res)

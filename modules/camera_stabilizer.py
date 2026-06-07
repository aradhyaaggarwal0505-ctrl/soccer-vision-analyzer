"""
CameraStabilizer
================
Uses Lucas-Kanade sparse optical flow to estimate the camera's own
translation between consecutive frames. Subtracting this from a player's
pixel displacement isolates true player motion from camera pan/zoom,
making speed estimates significantly more accurate.

Approach
--------
1. Detect Shi-Tomasi corner features in a masked region (away from the
   pitch centre where players move, to pick up static background features).
2. Track those corners frame-to-frame with calcOpticalFlowPyrLK.
3. Robustly estimate the dominant camera translation with RANSAC via
   estimateAffinePartial2D — this handles outlier points that moved
   because of player occlusion.
4. Return (dx, dy) in pixels: the camera's movement this frame.
"""

import cv2
import numpy as np


# Shi-Tomasi params
_CORNER_PARAMS = dict(
    maxCorners=200,
    qualityLevel=0.3,
    minDistance=7,
    blockSize=7,
)

# Lucas-Kanade params
_LK_PARAMS = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
)


class CameraStabilizer:
    """Estimates per-frame camera translation using sparse optical flow."""

    def __init__(self, frame_h: int, frame_w: int):
        self._h = frame_h
        self._w = frame_w
        self._prev_gray: np.ndarray | None = None
        self._prev_pts:  np.ndarray | None = None

        # Mask: ignore the central 50% of the frame (players live there).
        # We want background/static features at the edges.
        self._bg_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
        margin_y = frame_h // 4
        margin_x = frame_w // 4
        self._bg_mask[:margin_y, :]  = 255   # top strip
        self._bg_mask[-margin_y:, :] = 255   # bottom strip
        self._bg_mask[:, :margin_x]  = 255   # left strip
        self._bg_mask[:, -margin_x:] = 255   # right strip

    # ------------------------------------------------------------------
    def update(self, frame: np.ndarray) -> tuple[float, float]:
        """
        Call once per frame (in order). Returns (dx, dy) camera translation
        in pixels. Returns (0, 0) for the first frame.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None or self._prev_pts is None or len(self._prev_pts) < 10:
            self._prev_gray = gray
            self._prev_pts  = cv2.goodFeaturesToTrack(gray, mask=self._bg_mask,
                                                       **_CORNER_PARAMS)
            return 0.0, 0.0

        # Track previous corners into current frame
        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray, self._prev_pts, None, **_LK_PARAMS
        )

        if curr_pts is None or status is None:
            self._prev_gray = gray
            self._prev_pts  = cv2.goodFeaturesToTrack(gray, mask=self._bg_mask,
                                                       **_CORNER_PARAMS)
            return 0.0, 0.0

        good_prev = self._prev_pts[status == 1]
        good_curr = curr_pts[status == 1]

        dx, dy = 0.0, 0.0
        if len(good_prev) >= 4:
            # RANSAC affine estimate — robust to outliers (moving players)
            M, inliers = cv2.estimateAffinePartial2D(
                good_prev, good_curr,
                method=cv2.RANSAC,
                ransacReprojThreshold=3.0,
            )
            if M is not None:
                dx = float(M[0, 2])
                dy = float(M[1, 2])

        # Refresh feature points every frame for robustness
        self._prev_gray = gray
        self._prev_pts  = cv2.goodFeaturesToTrack(gray, mask=self._bg_mask,
                                                   **_CORNER_PARAMS)
        return dx, dy

    # ------------------------------------------------------------------
    def adjust_position(
        self,
        pos: tuple[float, float],
        dx: float,
        dy: float,
    ) -> tuple[float, float]:
        """
        Subtract camera motion from a pixel position so downstream
        speed calculations reflect true player motion.
        """
        return pos[0] - dx, pos[1] - dy

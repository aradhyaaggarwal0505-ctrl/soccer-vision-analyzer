"""
ViewTransformer
===============
Maps pixel coordinates in the camera frame to real-world pitch coordinates
(in metres) using a planar homography.

Setup
-----
You need to provide four corresponding point pairs:
  - pixel_pts : four (x, y) pixel coordinates visible in the video
                (e.g. the four corners of the penalty box or centre circle)
  - world_pts : the known real-world positions of those same points in metres,
                using a coordinate system where the pitch centre is (0, 0).

FIFA standard pitch: 105 m × 68 m.

Example — using the four corners of the full pitch:
    pixel_pts = [(52, 18), (1228, 18), (1228, 700), (52, 700)]
    world_pts = [(-52.5, 34), (52.5, 34), (52.5, -34), (-52.5, -34)]

Once calibrated, transform_point() converts any (px, py) → (mx, my).
This makes speed and distance calculations camera-agnostic.
"""

import cv2
import numpy as np


# Default calibration — override via config.yaml or constructor args.
# These assume a 1280×720 video where the full pitch spans the frame.
DEFAULT_PIXEL_PTS = np.float32([
    [52,   18],   # top-left corner
    [1228, 18],   # top-right corner
    [1228, 700],  # bottom-right corner
    [52,   700],  # bottom-left corner
])

DEFAULT_WORLD_PTS = np.float32([
    [-52.5,  34.0],
    [ 52.5,  34.0],
    [ 52.5, -34.0],
    [-52.5, -34.0],
])


class ViewTransformer:
    """
    Perspective homography: pixel coords → pitch metres.

    Parameters
    ----------
    pixel_pts : (4, 2) array of reference pixel points
    world_pts : (4, 2) array of matching real-world points (metres)
    """

    def __init__(
        self,
        pixel_pts: np.ndarray = DEFAULT_PIXEL_PTS,
        world_pts: np.ndarray = DEFAULT_WORLD_PTS,
    ):
        self._H, _ = cv2.findHomography(pixel_pts, world_pts, cv2.RANSAC, 5.0)
        if self._H is None:
            raise ValueError(
                "Homography estimation failed — check that pixel_pts and "
                "world_pts are four non-collinear, correctly corresponding points."
            )

    # ------------------------------------------------------------------
    def transform_point(self, px: float, py: float) -> tuple[float, float]:
        """Convert a single pixel point to pitch metres (mx, my)."""
        pt = np.array([[[px, py]]], dtype=np.float32)
        result = cv2.perspectiveTransform(pt, self._H)
        mx, my = float(result[0, 0, 0]), float(result[0, 0, 1])
        return mx, my

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        """
        Convert an (N, 2) pixel array to an (N, 2) world-coordinate array.
        """
        pts = points.reshape(-1, 1, 2).astype(np.float32)
        result = cv2.perspectiveTransform(pts, self._H)
        return result.reshape(-1, 2)

    # ------------------------------------------------------------------
    def distance_metres(
        self, p1: tuple[float, float], p2: tuple[float, float]
    ) -> float:
        """Euclidean distance in metres between two pixel points."""
        m1 = self.transform_point(*p1)
        m2 = self.transform_point(*p2)
        return float(np.hypot(m2[0] - m1[0], m2[1] - m1[1]))

    def speed_kmh(
        self,
        prev_px: tuple[float, float],
        curr_px: tuple[float, float],
        fps: float,
    ) -> float:
        """
        Speed in km/h between two consecutive pixel positions,
        corrected for perspective distortion.
        """
        dist_m   = self.distance_metres(prev_px, curr_px)
        speed_ms = dist_m * fps
        return speed_ms * 3.6

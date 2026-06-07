"""
MinimapRenderer
===============
Renders a bird's-eye pitch minimap with:
  • Voronoi space-control overlay  (coloured by team, semi-transparent)
  • Player dots coloured by team
  • Ball dot
  • Live possession percentage bar

This is the feature that differentiates this project from comparable repos.
Voronoi diagrams are used in professional sports analytics (Opta, StatsBomb)
to quantify how much of the pitch each team controls at any moment.

The minimap is composited into a corner of the main output frame.

Coordinate system
-----------------
World coords come from ViewTransformer: x ∈ [-52.5, 52.5] m (left→right),
y ∈ [-34, 34] m (top→bottom). We map these linearly onto the minimap canvas.
"""

import cv2
import numpy as np

try:
    from scipy.spatial import Voronoi
    _SCIPY_OK = True
except ImportError:
    _SCIPY_OK = False


# FIFA pitch dimensions (metres)
PITCH_W = 105.0
PITCH_H = 68.0


class MinimapRenderer:
    """
    Parameters
    ----------
    canvas_w, canvas_h : minimap pixel dimensions (default 315 × 204)
    alpha              : Voronoi overlay transparency
    """

    TEAM_COLORS = {
        0:  (0,  120, 255),   # Team A — orange
        1:  (255, 60,  60),   # Team B — blue-red
        -1: (160, 160, 160),  # unknown
    }

    def __init__(
        self,
        canvas_w: int = 315,
        canvas_h: int = 204,
        alpha: float = 0.45,
    ):
        self._W     = canvas_w
        self._H     = canvas_h
        self._alpha = alpha
        self._pitch_template = self._draw_pitch_template()

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------

    def _world_to_map(self, mx: float, my: float) -> tuple[int, int]:
        """World metres → minimap pixel (with a 4 px border)."""
        border = 4
        px = int((mx + PITCH_W / 2) / PITCH_W * (self._W - 2 * border)) + border
        py = int((my + PITCH_H / 2) / PITCH_H * (self._H - 2 * border)) + border
        return px, py

    # ------------------------------------------------------------------
    # Pitch template
    # ------------------------------------------------------------------

    def _draw_pitch_template(self) -> np.ndarray:
        canvas = np.full((self._H, self._W, 3), (34, 139, 34), dtype=np.uint8)
        c = (255, 255, 255)
        b = 4  # border
        W, H = self._W - 2 * b, self._H - 2 * b

        def p(mx, my):
            return self._world_to_map(mx, my)

        # Outer boundary
        cv2.rectangle(canvas, p(-52.5, -34), p(52.5, 34), c, 1)
        # Centre line
        cv2.line(canvas, p(0, -34), p(0, 34), c, 1)
        # Centre circle (radius 9.15 m)
        cr = int(9.15 / PITCH_W * W)
        cv2.circle(canvas, p(0, 0), cr, c, 1)
        cv2.circle(canvas, p(0, 0), 2,  c, -1)

        # Penalty boxes (left & right) 40.32 m wide × 16.5 m deep
        cv2.rectangle(canvas, p(-52.5, -20.16), p(-52.5 + 16.5, 20.16), c, 1)
        cv2.rectangle(canvas, p( 52.5, -20.16), p( 52.5 - 16.5, 20.16), c, 1)

        # Goal boxes 18.32 m wide × 5.5 m deep
        cv2.rectangle(canvas, p(-52.5, -9.16), p(-52.5 + 5.5, 9.16), c, 1)
        cv2.rectangle(canvas, p( 52.5, -9.16), p( 52.5 - 5.5, 9.16), c, 1)

        return canvas

    # ------------------------------------------------------------------
    # Voronoi space control
    # ------------------------------------------------------------------

    def _voronoi_overlay(
        self,
        player_world: dict[int, tuple[float, float]],
        team_map: dict[int, int],
    ) -> np.ndarray:
        """
        Returns an (H, W, 3) coloured overlay where each pixel is coloured
        by the nearest player's team — i.e. a Voronoi diagram.
        Uses scipy if available, falls back to nearest-centroid rasterisation.
        """
        overlay = np.zeros((self._H, self._W, 3), dtype=np.uint8)

        if not player_world:
            return overlay

        # Build list of (map_x, map_y, team_id)
        pts = []
        for tid, (mx, my) in player_world.items():
            px, py = self._world_to_map(mx, my)
            team   = team_map.get(tid, -1)
            pts.append((px, py, team))

        if not pts:
            return overlay

        # Rasterise: for each pixel find nearest player (vectorised)
        ys, xs = np.mgrid[0:self._H, 0:self._W]
        coords  = np.stack([xs.ravel(), ys.ravel()], axis=1)  # (N,2)

        pt_xy  = np.array([(p[0], p[1]) for p in pts], dtype=np.float32)
        # Broadcast distance computation
        diffs  = coords[:, None, :] - pt_xy[None, :, :]       # (N, M, 2)
        dists  = np.linalg.norm(diffs, axis=2)                 # (N, M)
        nearest = np.argmin(dists, axis=1)                     # (N,)

        colors_bgr = np.array(
            [self.TEAM_COLORS.get(pts[i][2], (160, 160, 160)) for i in range(len(pts))],
            dtype=np.uint8,
        )
        pixel_colors = colors_bgr[nearest].reshape(self._H, self._W, 3)
        return pixel_colors

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render(
        self,
        player_world: dict[int, tuple[float, float]],
        team_map: dict[int, int],
        ball_world: tuple[float, float] | None,
        possession_pct: dict[int, float],
    ) -> np.ndarray:
        """
        Returns a minimap image (H, W, 3) ready to composite onto a frame.

        Parameters
        ----------
        player_world  : {track_id: (mx, my)} in pitch metres
        team_map      : {track_id: team_id}
        ball_world    : (mx, my) or None
        possession_pct: {0: pct_A, 1: pct_B}
        """
        canvas = self._pitch_template.copy()

        # Voronoi overlay
        voronoi = self._voronoi_overlay(player_world, team_map)
        cv2.addWeighted(voronoi, self._alpha, canvas, 1.0 - self._alpha, 0, canvas)

        # Redraw pitch lines on top of the voronoi wash
        cv2.addWeighted(self._pitch_template, 0.3, canvas, 0.7, 0, canvas)

        # Player dots
        for tid, (mx, my) in player_world.items():
            px, py = self._world_to_map(mx, my)
            team   = team_map.get(tid, -1)
            color  = self.TEAM_COLORS.get(team, (160, 160, 160))
            cv2.circle(canvas, (px, py), 4, color, -1)
            cv2.circle(canvas, (px, py), 4, (255, 255, 255), 1)

        # Ball dot
        if ball_world is not None:
            bpx, bpy = self._world_to_map(*ball_world)
            cv2.circle(canvas, (bpx, bpy), 5, (0, 255, 255), -1)
            cv2.circle(canvas, (bpx, bpy), 5, (0, 0, 0),     1)

        # Possession bar at bottom
        bar_y = self._H - 14
        pct_a = possession_pct.get(0, 50.0)
        pct_b = possession_pct.get(1, 50.0)
        aw = int(self._W * pct_a / 100)
        cv2.rectangle(canvas, (0, bar_y), (aw, self._H),          (0, 120, 255), -1)
        cv2.rectangle(canvas, (aw, bar_y), (self._W, self._H),    (255, 60,  60), -1)
        cv2.putText(canvas, f"A {pct_a:.0f}%", (4, self._H - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        cv2.putText(canvas, f"{pct_b:.0f}% B", (aw + 4, self._H - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

        return canvas

    # ------------------------------------------------------------------
    def composite(
        self,
        frame: np.ndarray,
        minimap: np.ndarray,
        corner: str = "bottom-right",
        margin: int = 12,
    ) -> np.ndarray:
        """
        Paste minimap into a corner of frame (in-place).
        corner ∈ {"top-left", "top-right", "bottom-left", "bottom-right"}
        """
        fh, fw = frame.shape[:2]
        mh, mw = minimap.shape[:2]

        if corner == "bottom-right":
            y1, x1 = fh - mh - margin, fw - mw - margin
        elif corner == "bottom-left":
            y1, x1 = fh - mh - margin, margin
        elif corner == "top-right":
            y1, x1 = margin, fw - mw - margin
        else:
            y1, x1 = margin, margin

        # Border
        bordered = cv2.copyMakeBorder(minimap, 2, 2, 2, 2,
                                       cv2.BORDER_CONSTANT, value=(220, 220, 220))
        bh, bw = bordered.shape[:2]
        frame[y1 - 2 : y1 + bh - 2, x1 - 2 : x1 + bw - 2] = bordered
        return frame

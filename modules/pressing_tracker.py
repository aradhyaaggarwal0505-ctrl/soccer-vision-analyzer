"""
PressingIntensityTracker
========================
Measures how aggressively each team is pressing the ball carrier,
frame by frame, using world-coordinate player positions.

Definition used here (aligned with StatsBomb / Opta methodology)
-----------------------------------------------------------------
When team B has the ball, team A's pressing intensity for that frame =
the average distance (in metres) of team A's N nearest players to the
ball position.  Lower distance → higher press.

We convert this to a 0–100 "Pressing Index":
    index = clamp(100 × (1 − avg_dist / MAX_DIST), 0, 100)
where MAX_DIST = 30 m (a player 30+ m from the ball is not pressing).

A rolling window (default: 90 frames ≈ 3 s at 30 fps) smooths
single-frame noise before display.

Output
------
draw_gauge() composites a vertical split-bar gauge onto the frame
showing both teams' live pressing index side-by-side, colour-coded
red (high press) → yellow → green (low press).
"""

import collections
import math
import cv2
import numpy as np


MAX_DIST_M   = 30.0   # metres beyond which a player is not considered pressing
N_PRESSERS   = 3      # nearest N opponents used in the average
WINDOW_FRAMES = 90    # rolling window length


def _pressing_index(avg_dist: float) -> float:
    """Convert average distance (m) to a 0–100 pressing index."""
    return max(0.0, min(100.0, 100.0 * (1.0 - avg_dist / MAX_DIST_M)))


def _index_color(index: float) -> tuple:
    """
    Map pressing index (0–100) to BGR colour:
    0  → green  (relaxed)
    50 → yellow (moderate)
    100→ red    (high press)
    """
    t = index / 100.0
    if t < 0.5:
        # green → yellow
        r = int(255 * 2 * t)
        g = 255
    else:
        # yellow → red
        r = 255
        g = int(255 * 2 * (1 - t))
    return (0, g, r)   # BGR


class PressingIntensityTracker:
    """
    Parameters
    ----------
    window : int
        Rolling average window in frames.
    n_pressers : int
        Number of nearest opponents to average over.
    """

    def __init__(self, window: int = WINDOW_FRAMES, n_pressers: int = N_PRESSERS):
        self._window     = window
        self._n          = n_pressers
        # Deques of raw pressing index values per team
        self._history: dict[int, collections.deque] = {
            0: collections.deque(maxlen=window),
            1: collections.deque(maxlen=window),
        }

    # ------------------------------------------------------------------
    def update(
        self,
        ball_world: tuple[float, float] | None,
        player_world: dict[int, tuple[float, float]],
        team_map: dict[int, int],
        possession_team: int | None,
    ) -> dict[int, float]:
        """
        Compute this frame's pressing index for each team and push to
        rolling history. Returns {0: idx_A, 1: idx_B} smoothed values.

        The pressing team is the one NOT in possession.
        If possession is unknown, both teams' distances are computed.
        """
        if ball_world is None or not player_world:
            return {0: self.smoothed(0), 1: self.smoothed(1)}

        bx, by = ball_world

        # Separate players by team
        teams: dict[int, list[tuple[float, float]]] = {0: [], 1: []}
        for tid, pos in player_world.items():
            t = team_map.get(tid, -1)
            if t in (0, 1):
                teams[t].append(pos)

        for pressing_team in (0, 1):
            # If we know possession, only the non-possessing team is pressing
            if possession_team is not None and pressing_team == possession_team:
                # Possessing team: index = 0 (they're not pressing)
                self._history[pressing_team].append(0.0)
                continue

            candidates = teams[pressing_team]
            if not candidates:
                self._history[pressing_team].append(0.0)
                continue

            # Distances of this team's players to the ball
            dists = sorted(
                math.hypot(px - bx, py - by) for px, py in candidates
            )
            nearest = dists[: self._n]
            avg_dist = sum(nearest) / len(nearest)
            idx = _pressing_index(avg_dist)
            self._history[pressing_team].append(idx)

        return {0: self.smoothed(0), 1: self.smoothed(1)}

    # ------------------------------------------------------------------
    def smoothed(self, team: int) -> float:
        """Rolling average pressing index for a team (0–100)."""
        h = self._history.get(team, [])
        return sum(h) / len(h) if h else 0.0

    # ------------------------------------------------------------------
    def draw_gauge(
        self,
        frame: np.ndarray,
        x: int,
        y: int,
        bar_h: int = 80,
        bar_w: int = 18,
        gap: int = 6,
    ) -> None:
        """
        Draw a side-by-side vertical gauge for both teams at pixel (x, y).
        Team A is on the left, Team B on the right. Bar fills from bottom.

        Layout (each team):
            ┌────┐  ← bar_w wide, bar_h tall
            │████│  ← filled portion = index %
            └────┘
             A 72   ← label + value
        """
        idx_a = self.smoothed(0)
        idx_b = self.smoothed(1)

        label_y = y + bar_h + 16

        for i, (idx, label) in enumerate([(idx_a, "A"), (idx_b, "B")]):
            bx = x + i * (bar_w + gap)
            fill_h = int(bar_h * idx / 100)
            color  = _index_color(idx)

            # Background
            cv2.rectangle(frame, (bx, y), (bx + bar_w, y + bar_h),
                          (50, 50, 50), -1)
            # Filled portion (bottom-up)
            if fill_h > 0:
                cv2.rectangle(frame,
                              (bx, y + bar_h - fill_h),
                              (bx + bar_w, y + bar_h),
                              color, -1)
            # Border
            cv2.rectangle(frame, (bx, y), (bx + bar_w, y + bar_h),
                          (200, 200, 200), 1)
            # Label
            cv2.putText(frame, f"{label} {idx:.0f}",
                        (bx - 2, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1)

        # Header label
        cv2.putText(frame, "Press",
                    (x - 1, y - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)

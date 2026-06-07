"""
PossessionTracker
=================
Determines which team has possession each frame by finding the player
closest to the ball centroid. Accumulates frame counts per team and
computes running possession percentages.

Also tracks per-player possession frames for individual stats.
"""

import math
import collections


class PossessionTracker:
    """
    Parameters
    ----------
    max_possession_dist_px : float
        If the nearest player is further than this distance (pixels) from
        the ball, the frame is logged as 'contested' (no team possession).
    """

    def __init__(self, max_possession_dist_px: float = 120.0):
        self._max_dist   = max_possession_dist_px
        self._team_frames: dict[int, int] = {0: 0, 1: 0}  # team_id → frames
        self._player_frames: dict[int, int] = collections.defaultdict(int)
        self._contested  = 0
        self._last_team: int | None = None   # smoothing: carry last team
        self._carry_budget = 0               # frames to carry last team

    # ------------------------------------------------------------------
    def update(
        self,
        ball_pos: tuple[float, float] | None,
        player_positions: dict[int, tuple[float, float]],  # track_id → (cx, cy)
        team_map: dict[int, int],                           # track_id → team_id
    ) -> int | None:
        """
        Returns the team_id (0 or 1) in possession this frame, or None.
        Updates internal counters.
        """
        if ball_pos is None:
            # No ball detected — carry previous possession briefly
            if self._carry_budget > 0:
                self._carry_budget -= 1
                if self._last_team is not None:
                    self._team_frames[self._last_team] += 1
                return self._last_team
            self._contested += 1
            return None

        bx, by = ball_pos
        nearest_id   = None
        nearest_dist = float("inf")

        for tid, (cx, cy) in player_positions.items():
            dist = math.hypot(cx - bx, cy - by)
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_id   = tid

        if nearest_id is None or nearest_dist > self._max_dist:
            self._contested += 1
            self._last_team    = None
            self._carry_budget = 0
            return None

        team = team_map.get(nearest_id, -1)
        if team not in (0, 1):
            self._contested += 1
            return None

        self._team_frames[team] += 1
        self._player_frames[nearest_id] += 1
        self._last_team    = team
        self._carry_budget = 5   # carry for up to 5 frames after ball loss
        return team

    # ------------------------------------------------------------------
    def possession_pct(self) -> dict[int, float]:
        """Returns {0: pct_A, 1: pct_B} as percentages (0–100)."""
        total = self._team_frames[0] + self._team_frames[1]
        if total == 0:
            return {0: 0.0, 1: 0.0}
        return {
            0: self._team_frames[0] / total * 100,
            1: self._team_frames[1] / total * 100,
        }

    def player_possession_frames(self) -> dict[int, int]:
        return dict(self._player_frames)

    def draw_possession_bar(self, frame, x: int, y: int, bar_w: int = 300) -> None:
        """Draw a horizontal possession bar onto the frame at (x, y)."""
        import cv2
        pct = self.possession_pct()
        a_w = int(bar_w * pct[0] / 100)
        b_w = bar_w - a_w

        # Team A (orange)
        cv2.rectangle(frame, (x, y), (x + a_w, y + 20), (0, 120, 255), -1)
        # Team B (blue)
        cv2.rectangle(frame, (x + a_w, y), (x + bar_w, y + 20), (255, 60, 60), -1)
        # Labels
        cv2.putText(frame, f"A {pct[0]:.0f}%", (x + 4, y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"{pct[1]:.0f}% B", (x + a_w + 4, y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, "Possession", (x, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

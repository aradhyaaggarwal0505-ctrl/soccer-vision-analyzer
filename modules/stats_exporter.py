"""
StatsExporter
=============
Accumulates per-player and per-team statistics over the full clip and
exports them to CSV and JSON at the end of the pipeline.

Tracked metrics
---------------
Per player:
  - team assignment (A / B)
  - total distance covered (metres)
  - top speed (km/h)
  - average speed (km/h)
  - possession frames (frames nearest to ball)
  - zone time (frames spent in each of 6 zones)

Per team:
  - total possession %
  - combined distance covered
  - player count
"""

import csv
import json
import collections
from pathlib import Path
from datetime import datetime


class StatsExporter:

    def __init__(self, fps: float):
        self._fps       = fps

        # Per-player state
        self._distance:   dict[int, float]       = collections.defaultdict(float)
        self._top_speed:  dict[int, float]       = collections.defaultdict(float)
        self._speed_hist: dict[int, list[float]] = collections.defaultdict(list)
        self._team_map:   dict[int, int]         = {}

    # ------------------------------------------------------------------
    def update(
        self,
        track_id: int,
        team_id: int,
        speed_kmh: float,
        dist_delta_m: float,
    ) -> None:
        """Call once per player per frame."""
        self._team_map[track_id]  = team_id
        self._distance[track_id] += dist_delta_m
        self._top_speed[track_id] = max(self._top_speed[track_id], speed_kmh)
        self._speed_hist[track_id].append(speed_kmh)

    # ------------------------------------------------------------------
    def _player_rows(self, possession_frames: dict[int, int]) -> list[dict]:
        rows = []
        for tid in sorted(self._distance.keys()):
            speeds = self._speed_hist[tid]
            avg_spd = sum(speeds) / len(speeds) if speeds else 0.0
            team_id = self._team_map.get(tid, -1)
            team_label = {0: "A", 1: "B"}.get(team_id, "?")

            rows.append({
                "track_id":          tid,
                "team":              team_label,
                "distance_m":        round(self._distance[tid], 1),
                "top_speed_kmh":     round(self._top_speed[tid], 1),
                "avg_speed_kmh":     round(avg_spd, 1),
                "possession_frames": possession_frames.get(tid, 0),
            })
        return rows

    def _team_summary(
        self,
        possession_pct: dict[int, float],
    ) -> list[dict]:
        team_dist  = {0: 0.0, 1: 0.0}
        team_count = {0: 0,   1: 0}
        for tid, dist in self._distance.items():
            t = self._team_map.get(tid, -1)
            if t in (0, 1):
                team_dist[t]  += dist
                team_count[t] += 1
        return [
            {
                "team":            "A",
                "possession_pct":  round(possession_pct.get(0, 0), 1),
                "total_distance_m": round(team_dist[0], 1),
                "player_count":    team_count[0],
            },
            {
                "team":            "B",
                "possession_pct":  round(possession_pct.get(1, 0), 1),
                "total_distance_m": round(team_dist[1], 1),
                "player_count":    team_count[1],
            },
        ]

    # ------------------------------------------------------------------
    def export(
        self,
        output_dir: str | Path,
        possession_pct: dict[int, float],
        possession_frames: dict[int, int],
        video_path: str = "",
    ) -> None:
        """Write player_stats.csv, team_summary.csv, and full_stats.json."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        player_rows = self._player_rows(possession_frames)
        team_rows   = self._team_summary(possession_pct)

        # Player CSV
        if player_rows:
            player_csv = out / "player_stats.csv"
            with open(player_csv, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=player_rows[0].keys())
                writer.writeheader()
                writer.writerows(player_rows)
            print(f"  → {player_csv}")

        # Team summary CSV
        team_csv = out / "team_summary.csv"
        with open(team_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=team_rows[0].keys())
            writer.writeheader()
            writer.writerows(team_rows)
        print(f"  → {team_csv}")

        # Full JSON
        full = {
            "metadata": {
                "video":      video_path,
                "fps":        self._fps,
                "exported_at": datetime.utcnow().isoformat() + "Z",
            },
            "team_summary":  team_rows,
            "player_stats":  player_rows,
        }
        json_path = out / "full_stats.json"
        with open(json_path, "w") as f:
            json.dump(full, f, indent=2)
        print(f"  → {json_path}")

"""
Soccer Vision Analyzer — main pipeline
=======================================
Run:
    python analyze.py --video match.mp4 --output out.mp4 --api_key KEY

Pipeline stages
---------------
1. YOLOv8 inference              via Roboflow Inference SDK
2. ByteTrack multi-object tracking  via Supervision
3. Camera motion compensation    CameraStabilizer (Lucas-Kanade optical flow)
4. Perspective-correct speed     ViewTransformer  (homography → real metres)
5. Ball possession tracking      PossessionTracker
6. Pressing intensity gauge      PressingIntensityTracker (rolling nearest-opponent dist)
7. Voronoi space-control minimap MinimapRenderer
8. Per-player stats export       StatsExporter    (CSV + JSON)

Custom overlays per frame
-------------------------
• Team-coloured bounding boxes with persistent track IDs
• Fading motion trails per player
• Pressing intensity gauge (vertical bars, red→green, per team)
• Ball marker with perspective-corrected speed in km/h
• Possession bar (live %)
• Bird's-eye minimap with Voronoi space control (bottom-right corner)
• HUD: frame / player count / ball speed
"""

import argparse
import collections
import math
from pathlib import Path

import cv2
import numpy as np
from inference import get_model
import supervision as sv

from modules import (
    CameraStabilizer,
    ViewTransformer,
    PossessionTracker,
    PressingIntensityTracker,
    MinimapRenderer,
    StatsExporter,
)


# ──────────────────────────────────────────────────────────────────────
# Constants — override via config.yaml or CLI if needed
# ──────────────────────────────────────────────────────────────────────

TRAIL_LENGTH     = 40
BALL_CLASS_ID    = 0
PLAYER_CLASS_IDS = [1, 2]
TEAM_COLORS      = {0: (0, 120, 255), 1: (255, 60, 60), -1: (170, 170, 170)}


# ──────────────────────────────────────────────────────────────────────
# Drawing helpers
# ──────────────────────────────────────────────────────────────────────

def draw_trail(frame, trail, color):
    for i in range(1, len(trail)):
        alpha = i / len(trail)
        c = tuple(int(ch * alpha) for ch in color)
        cv2.line(frame, trail[i - 1], trail[i], c, max(1, int(3 * alpha)))


def dominant_color(frame, bbox):
    x1, y1, x2, y2 = map(int, bbox)
    h = y2 - y1
    torso = frame[y1 + h // 3 : y1 + 2 * h // 3, x1:x2]
    return torso.reshape(-1, 3).mean(axis=0) if torso.size else np.array([128, 128, 128])


def assign_teams(colors):
    if len(colors) < 2:
        return {tid: 0 for tid in colors}
    ids  = list(colors.keys())
    data = np.array([colors[i] for i in ids], dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, _ = cv2.kmeans(data, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    return {tid: int(labels[i]) for i, tid in enumerate(ids)}


def draw_hud(frame, frame_idx, ball_speed, player_count):
    h, w = frame.shape[:2]
    lines = [
        f"Frame   : {frame_idx}",
        f"Players : {player_count}",
        f"Ball    : {ball_speed:.1f} km/h" if ball_speed >= 0 else "Ball    : --",
    ]
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (w - 290, 30 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)


# ──────────────────────────────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────────────────────────────

def process_video(video_path, output_path, api_key, model_id,
                  confidence=0.4, stats_dir="stats"):

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open: {video_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                          fps, (width, height))

    # ── Module initialisation ─────────────────────────────────────────
    print(f"Loading model '{model_id}' …")
    model   = get_model(model_id=model_id, api_key=api_key)
    tracker = sv.ByteTrack(track_activation_threshold=confidence,
                           lost_track_buffer=60, frame_rate=int(fps))

    stabilizer  = CameraStabilizer(height, width)
    transformer = ViewTransformer()           # calibrate pixel_pts/world_pts for your video
    possession  = PossessionTracker(max_possession_dist_px=120)
    pressing    = PressingIntensityTracker(window=90, n_pressers=3)
    minimap     = MinimapRenderer()
    exporter    = StatsExporter(fps)

    box_ann   = sv.BoxAnnotator(thickness=2)
    label_ann = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)

    # ── Per-frame state ───────────────────────────────────────────────
    trails:        dict[int, collections.deque] = collections.defaultdict(
        lambda: collections.deque(maxlen=TRAIL_LENGTH))
    prev_world:    dict[int, tuple] = {}
    jersey_colors: dict[int, np.ndarray] = {}
    team_map:      dict[int, int] = {}
    ball_world_pos = None
    possession_team = None
    frame_idx = 0

    print(f"Processing {total} frames …")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # ── Camera stabilisation ──────────────────────────────────────
        dx, dy = stabilizer.update(frame)

        # ── Inference + tracking ──────────────────────────────────────
        results    = model.infer(frame, confidence=confidence)[0]
        detections = sv.Detections.from_inference(results)
        detections = tracker.update_with_detections(detections)

        ball_mask   = np.isin(detections.class_id, BALL_CLASS_ID)
        player_mask = np.isin(detections.class_id, PLAYER_CLASS_IDS)
        ball_dets   = detections[ball_mask]
        player_dets = detections[player_mask]

        # ── Ball position + speed (perspective-corrected) ─────────────
        ball_speed = -1.0
        ball_world_pos = None
        if len(ball_dets) > 0:
            bx = int((ball_dets.xyxy[0][0] + ball_dets.xyxy[0][2]) / 2)
            by = int((ball_dets.xyxy[0][1] + ball_dets.xyxy[0][3]) / 2)
            # subtract camera motion before transforming
            bx_adj = bx - dx
            by_adj = by - dy
            ball_world_pos = transformer.transform_point(bx_adj, by_adj)

        # ── Player processing ─────────────────────────────────────────
        zone_counts    = collections.Counter()
        player_pos_px  = {}   # tid → (cx, cy) pixels
        player_pos_wld = {}   # tid → (mx, my) world metres

        for bbox, tid in zip(player_dets.xyxy,
                             player_dets.tracker_id or []):
            if tid is None:
                continue

            cx = int((bbox[0] + bbox[2]) / 2)
            cy = int((bbox[1] + bbox[3]) / 2)

            # Camera-compensated pixel position
            cx_adj = cx - dx
            cy_adj = cy - dy

            # Perspective transform → world metres
            mx, my = transformer.transform_point(cx_adj, cy_adj)
            player_pos_px[tid]  = (cx, cy)
            player_pos_wld[tid] = (mx, my)

            # Speed via real-world distance
            spd = 0.0
            if tid in prev_world:
                pm, cm = prev_world[tid], (mx, my)
                dist_m = math.hypot(cm[0] - pm[0], cm[1] - pm[1])
                spd    = dist_m * fps * 3.6          # km/h
                spd    = min(spd, 45.0)              # clamp outliers

            prev_world[tid] = (mx, my)

            # Trail (pixel space for drawing)
            trails[tid].append((cx, cy))

            # Zone
            zone_id = get_zone(cx, cy, width, height)
            zone_counts[zone_id] += 1

            # Jersey colour sample
            if frame_idx % 5 == 0:
                jersey_colors[tid] = dominant_color(frame, bbox)

            # Stats accumulation
            dist_delta = math.hypot(mx - prev_world.get(tid, (mx, my))[0],
                                     my - prev_world.get(tid, (mx, my))[1])
            exporter.update(tid, team_map.get(tid, -1), spd, dist_delta)

        # Recluster teams every 30 frames
        if frame_idx % 30 == 0 and len(jersey_colors) >= 2:
            team_map = assign_teams(jersey_colors)

        # ── Possession ────────────────────────────────────────────────
        ball_px_pos = None
        if ball_world_pos is not None and len(ball_dets) > 0:
            ball_px_pos = (
                int((ball_dets.xyxy[0][0] + ball_dets.xyxy[0][2]) / 2),
                int((ball_dets.xyxy[0][1] + ball_dets.xyxy[0][3]) / 2),
            )

        possession_team = possession.update(ball_px_pos, player_pos_px, team_map)
        poss_pct = possession.possession_pct()

        # ── Pressing intensity ────────────────────────────────────────
        pressing.update(ball_world_pos, player_pos_wld, team_map, possession_team)

        # ── Draw layers ───────────────────────────────────────────────

        # 1. Player trails
        for tid, trail in trails.items():
            color = TEAM_COLORS.get(team_map.get(tid, -1), TEAM_COLORS[-1])
            draw_trail(frame, list(trail), color)

        # 3. Bounding boxes + labels
        if len(player_dets) > 0:
            labels = [
                f"{'A' if team_map.get(tid, -1) == 0 else 'B' if team_map.get(tid, -1) == 1 else '?'}#{tid}"
                for tid in (player_dets.tracker_id or [])
            ]
            frame = box_ann.annotate(scene=frame, detections=player_dets)
            frame = label_ann.annotate(scene=frame, detections=player_dets, labels=labels)

        # 4. Ball
        if ball_px_pos:
            cv2.circle(frame, ball_px_pos, 10, (0, 255, 255), 2)
            cv2.circle(frame, ball_px_pos,  3, (0, 255, 255), -1)

        # 5. Possession bar (top-left)
        possession.draw_possession_bar(frame, x=12, y=12, bar_w=280)

        # 6. Pressing intensity gauge (below possession bar)
        pressing.draw_gauge(frame, x=12, y=50, bar_h=80, bar_w=18, gap=6)

        # 8. HUD (top-right)
        draw_hud(frame, frame_idx, ball_speed, len(player_dets))

        # 9. Minimap (bottom-right)
        mini = minimap.render(player_pos_wld, team_map, ball_world_pos, poss_pct)
        frame = minimap.composite(frame, mini, corner="bottom-right")

        out.write(frame)

        if frame_idx % 50 == 0:
            pct = frame_idx / total * 100 if total else 0
            print(f"  {frame_idx}/{total}  ({pct:.1f}%)  "
                  f"possession A={poss_pct[0]:.0f}% B={poss_pct[1]:.0f}%")

    cap.release()
    out.release()

    # ── Export stats ──────────────────────────────────────────────────
    print(f"\nExporting stats to '{stats_dir}/' …")
    exporter.export(
        output_dir=stats_dir,
        possession_pct=poss_pct,
        possession_frames=possession.player_possession_frames(),
        video_path=video_path,
    )
    print(f"\n✓ Done. Video → {output_path}")


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Soccer Vision Analyzer")
    p.add_argument("--video",      required=True)
    p.add_argument("--output",     default="output.mp4")
    p.add_argument("--api_key",    required=True)
    p.add_argument("--model_id",   default="football-players-detection/12")
    p.add_argument("--confidence", type=float, default=0.4)
    p.add_argument("--stats_dir",  default="stats")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process_video(
        video_path=args.video,
        output_path=args.output,
        api_key=args.api_key,
        model_id=args.model_id,
        confidence=args.confidence,
        stats_dir=args.stats_dir,
    )

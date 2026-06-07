# ⚽ Soccer Vision Analyzer

A modular computer vision pipeline for real-time soccer match analysis — built on top of a YOLOv8 detection model with a fully custom post-processing layer for tracking, team classification, space control, and spatiotemporal analytics.

---

## Pipeline

```
Video Input
    │
    ▼
YOLOv8 Detection  (Roboflow Inference SDK)
    │  raw detections per frame
    ▼
ByteTrack Multi-Object Tracker  ◄── persistent IDs across frames + occlusions
    │
    ├──► CameraStabilizer       Lucas-Kanade optical flow → camera translation (dx, dy)
    │                           Subtracts camera pan/zoom before speed calculation
    │
    ├──► ViewTransformer        Homography: pixel → real-world pitch metres
    │                           Makes speed/distance measurements camera-agnostic
    │
    ├──► PossessionTracker      Nearest-player-to-ball heuristic → team possession %
    │                           Carry logic handles brief ball-loss frames
    │
    ├──► MinimapRenderer        Bird's-eye pitch with Voronoi space control overlay
    │                           Rasterised per-pixel nearest-player → team colour
    │
    ├──► StatsExporter          Per-player CSV: distance, top speed, zone time, possession
    │                           Per-team CSV + full JSON
    │
    └──► Frame Compositor       Trails · zone grid · boxes · possession bar · HUD
    │
    ▼
Annotated Video + stats/
```

---

## Features

### 🎥 Camera Motion Compensation
Sparse Lucas-Kanade optical flow tracks background corner features (Shi-Tomasi) in the pitch perimeter — away from player regions. RANSAC affine estimation robustly filters out feature points on moving players. The resulting (dx, dy) camera translation is subtracted from all player positions before any speed calculation, eliminating the systematic overestimation that plagues naive pixel-displacement approaches.

### 🗺️ Perspective-Correct Speed & Distance
A planar homography maps four user-calibrated pixel landmarks to their known real-world pitch coordinates (FIFA standard: 105 m × 68 m). All speed and distance computations use the transformed world coordinates, making measurements camera-angle-agnostic. Typical outputs: walking ~5 km/h, jogging ~10–12 km/h, sprinting ~28–34 km/h — consistent with published GPS tracking data.

### 👕 Team Colour Classification
The torso region (middle third vertically) of each bounding box is sampled for its mean BGR value. K-means (k=2) clusters all detected players into two teams, re-run every 30 frames to adapt to lighting changes and camera cuts. Unknown/referee detections are kept separate.

### ⚽ Ball Possession Tracking
Each frame is classified by finding the player whose (camera-compensated) centroid is closest to the ball. A 5-frame carry buffer prevents possession flickering during brief occlusions. Running frame counts convert to live possession percentages displayed as an overlay bar.

### 🔷 Voronoi Space Control Minimap
The project's key differentiator from comparable repos. A bird's-eye 315×204 px pitch minimap is composited into the bottom-right corner of every frame. The background is a rasterised Voronoi diagram: each pixel is coloured by the team of the nearest player in world-coordinate space. This quantifies *territorial control* — a metric used by Opta and StatsBomb in professional match analysis — and makes the output visually distinct at a glance.

### 📊 Per-Player Stats Export
At the end of the clip, three files are written to `stats/`:

| File | Contents |
|------|----------|
| `player_stats.csv` | distance (m), top speed (km/h), avg speed, possession frames, time per zone |
| `team_summary.csv` | possession %, combined distance, player count |
| `full_stats.json`  | Everything above + metadata (video path, FPS, export timestamp) |

### 🏃 Motion Trails + Zone Overlay
Fading polylines (last 40 frames) per tracked player ID, coloured by team. A 2×3 zone grid shows live player-count per pitch third with a semi-transparent green intensity map.

---

## Module Structure

```
soccer-vision/
├── analyze.py               Main pipeline & CLI
├── modules/
│   ├── camera_stabilizer.py  Lucas-Kanade optical flow
│   ├── view_transformer.py   Perspective homography
│   ├── possession_tracker.py Ball possession logic
│   ├── minimap.py            Voronoi minimap renderer
│   └── stats_exporter.py     CSV / JSON export
├── config.yaml
└── requirements.txt
```

---

## Getting Started

```bash
git clone https://github.com/YOUR_USERNAME/soccer-vision-analyzer
cd soccer-vision-analyzer
pip install -r requirements.txt

python analyze.py \
  --video   match_clip.mp4 \
  --output  analyzed.mp4 \
  --api_key YOUR_ROBOFLOW_KEY \
  --model_id football-players-detection/12 \
  --stats_dir stats/
```

### Calibrate the homography (important)

Open `modules/view_transformer.py` and update `DEFAULT_PIXEL_PTS` with four pixel locations visible in your video that correspond to known pitch landmarks (e.g. penalty box corners). Set `DEFAULT_WORLD_PTS` to their real-world coordinates in metres from the pitch centre. Poor calibration is the single biggest source of speed inaccuracy.

---

## Stack

| Component | Library |
|-----------|---------|
| Object detection | `inference` — YOLOv8 via Roboflow |
| Multi-object tracking | `supervision` — ByteTrack |
| Optical flow | `opencv-python` — Lucas-Kanade + RANSAC |
| Homography | `opencv-python` — findHomography |
| Voronoi rasterisation | `numpy` (vectorised nearest-centroid) |
| Stats export | Python stdlib `csv` + `json` |

---

## Limitations & Future Work

- **Full homography calibration UI** — a click-to-calibrate tool would make `view_transformer.py` setup much easier.
- **Automatic pitch keypoint detection** — replace manual calibration with a YOLOv8 keypoint model trained on pitch lines (Roboflow has a public dataset for this).
- **Formation detection** — cluster the median positions of each team's outfield players to infer 4-3-3 vs 4-4-2 etc.
- **Event detection** — identify shots, corners, and throw-ins from ball trajectory changes.
- **Minimap trails** — extend Voronoi map to show cumulative player path overlays (heatmap-style).

---

## License

MIT

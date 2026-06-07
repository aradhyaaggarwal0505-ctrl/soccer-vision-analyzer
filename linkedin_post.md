# LinkedIn Post

---

Built a soccer match analysis pipeline from scratch using computer vision 🎥⚽

Most tracking demos stop at drawing bounding boxes. I wanted to go deeper — so I wrote a custom post-processing layer on top of a YOLOv8 detection model that turns raw detections into actual match intelligence:

🏃 **Player motion trails** — fading polylines per tracked ID using ByteTrack, so you can visually read pressing patterns and runs in behind

🗺️ **Pitch zone occupancy** — a 6-zone grid that updates live with player counts, showing defensive shape and compactness in real time

⚡ **Ball speed estimation** — pixel displacement between frames converted to km/h using a perspective-calibrated pixels-per-metre factor (~100+ km/h on shots, which checks out against published tracking data)

👕 **Team classification** — K-means clustering (k=2) on jersey BGR values sampled from each player's torso region, re-run every 30 frames to handle camera cuts

The stack: `inference` SDK for YOLOv8 inference, `supervision` for ByteTrack multi-object tracking, and OpenCV/NumPy for all the custom overlay logic.

The interesting challenge wasn't the detection — it was maintaining consistent track IDs across occlusions, tuning the Kalman filter buffer so players don't get re-IDed after a brief screen, and calibrating the speed model to the camera's field of view.

Code + README on GitHub → [link]

#ComputerVision #MachineLearning #SportsAnalytics #Python #YOLOv8 #OpenCV

---

> **Tip:** Post the analyzed video clip as the media attachment — LinkedIn autoplay on video gets significantly more reach than a static image. Keep the clip under 30 seconds for best engagement.

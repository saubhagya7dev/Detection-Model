# Trace one drone in a video

From the repository root, activate the project environment and install the requirements. For an existing installation, the only new dependency is `imageio-ffmpeg==0.8.2`.

```bash
python track_drone.py examples/ORQA0005.mp4 outputs/flight.mp4
```

Choose a fresh output name each run. Use `--device cpu` to force CPU inference. The default uses CUDA when available. The CLI writes H.264 video with the first audio stream encoded as AAC when present. It assumes a constant frame rate. The cyan line shows two seconds of image coordinates, including camera movement. Gaps clear the trail.

The matching `.jsonl` has one record per zero-based frame. A null track means no accepted observation. Otherwise it includes an ID, center in pixels from the upper left, method and detector score. The tracker builds its template from the input automatically.

- `detector` uses a DRONE detection scoring at least 0.35 from the latest visible checkpoint. The current V3 uses a MobileNetV2 backbone and YOLOv2-style head.
- `low` uses a detection scoring at least 0.08 in a second association pass. The single-target ByteTrack adaptation predicts position and size with a Kalman filter and selects the best overlapping box in each pass. Only a strong detection starts a track.
- `template` uses local OpenCV normalized correlation without a detector score. The tracker also refines detector centers using the current template and dark silhouette. It can recover near the last position for 45 missed frames. After that a strong detection starts a new ID.

This mode is tuned for a small dark drone against open sky. Clutter, large scale changes, a bright drone or several targets can cause misses or drift. It runs separately from the desktop review tracker. ORQA0005 was used for tuning. Performance on that recording is not an independent accuracy estimate.

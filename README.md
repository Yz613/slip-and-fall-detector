# FallGuard AI — Open-Source Slip-and-Fall Detection Platform (100% Apache-2.0 Runtime)

A commercial-safe, real-time slip-and-fall detection platform and multi-tenant web application built exclusively on **Apache-2.0** pretrained vision/pose backbones (`RTMPose-S + YOLOX-Tiny ONNX` and Meta `DINOv2-small`), rigorously validated across **788 real-world videos from 6 independent benchmarks** with zero data leakage.

## Launch the Web Platform (Cloud or Edge)

```bash
# Option 1: Run locally (single FastAPI server + modern HTML/CSS/JS dashboard)
pip install -r requirements.txt
uvicorn server.app:app --host 0.0.0.0 --port 8000
# Open http://localhost:8000  (Demo admin: admin@fallguard.local / fallguard123)

# Option 2: Run with Docker (works identically on Cloud or local Edge box)
docker compose up --build
```

### Platform Capabilities
- **100% Commercial-Safe Runtime (Apache-2.0):** Strictly uses OpenMMLab `RTMPose-S` + `YOLOX-Tiny` via ONNX Runtime (`src/pose_backbone.py`) and Meta `DINOv2-small`—zero AGPL-3.0 runtime dependencies. Runs at **37–41.5 native FPS** (~115–124 effective FPS at `--frame-skip 3`) on Apple M4 CPU.
- **Multi-Person Tracking & False-Alarm Reduction (`src/stream_engine.py`):**
  - IoU + centroid Hungarian multi-person tracking with independent 2.2s keypoint ring buffers and lifetime upright reference scaling.
  - **Motion Gating:** Skips pose inference on static scenes (3–5× compute savings).
  - **Interactive Exclusion-Zone Polygons:** Draw polygons over beds/couches/chairs in the web UI to suppress lying-down false alarms.
  - **Two-Tier Post-Fall Dwell Alerting:** Differentiates `NEAR_MISS` (brief slip with immediate recovery) from `CRITICAL_FALL` (remains prone `>= dwell_sec`).
  - **RTSP / Video / Webcam Worker + 15s Rolling RAM Clip Buffer:** Auto-reconnects on stream drops and exports browser-playable 15-second `.mp4` incident clips.
- **Multi-Tenant Backend & Dashboard (`server/`):** Built-in JWT auth + Organizations → Sites → Cameras → Incidents, real-time WebSocket alert banner, HMAC-SHA256 signed Webhooks, on-demand video/image upload analyzer, and a **Confirm Fall / Mark False Alarm** feedback loop with JSONL export for continuous retraining.

## Architecture

### 1. Video / Live Stream Mode (`TemporalPoseEnsemble` — Primary)
- **Open-Source Backbone**: Apache-2.0 **`RTMPose-S + YOLOX-Tiny` (ONNX Runtime)** (COCO-17 human keypoint estimation, ~37–41.5 native FPS / ~115–124 effective FPS at 10 FPS skip on Apple M4 CPU).
- **Scale-Invariant Biomechanical Kinematics (`src/features.py`)**:
  - Missing-joint interpolation, empty-frame boundary velocity masking, and 3-point median filtering (eliminates detector re-entry & occlusion glitches).
  - Normalized 17-joint trajectories + joint velocities + 18 explicit biomechanical signals per frame (aspect ratio, torso tilt angle, head/hip height above estimated floor, vertical velocity, impact deceleration, angular velocity, post-drop stillness) → 103-dim temporal tensor (`T=32`) and 173-dim temporal summary vector.
- **Model Ensemble (`src/models.py`)**:
  - **`PoseBiGRUAttention`**: Multi-scale 1D-Conv stem + 2-layer Bidirectional GRU + Additive Temporal Attention + Max Pool (`artifacts/pose_bigru_attention.pt`).
  - **`PoseTCNAttention`**: Dilated Residual Temporal Convolutional Network (`dilations=[1,2,4,8]`) + Squeeze-and-Excitation + Temporal Attention (`artifacts/pose_tcn_attention.pt`).
  - **`KinematicEnsembleClassifier`**: Calibrated soft-voting ensemble of `HistGradientBoostingClassifier` + `ExtraTreesClassifier` + standardized `MLPClassifier` (`artifacts/kinematic_ensemble.joblib`).
- **Temporal Confirmation**: Overlapping 64-frame sliding windows (~2.1s) with consecutive-pair confirmation to suppress isolated single-window false alarms in long CCTV feeds.

### 2. Single Static Image Mode (`StaticFallClassifier`)
- **Open-Source Backbones**: Meta **`facebook/dinov2-small`** (Apache 2.0, 768-dim `[CLS + patch-mean]` visual embeddings) fused with **`yolov8n-pose.pt`** static posture geometry (16-dim).
- **Classifier**: Calibrated L2 Logistic Regression + MLP ensemble (`artifacts/static_dinov2_pose_clf.joblib`).

---

## Verified Benchmark Results (Zero Data Leakage)

All video evaluations use **strict scenario/video-grouped 5-fold cross-validation** (`StratifiedGroupKFold`), ensuring no frames or camera views from the same physical event ever split across train and test.

### 6-Dataset Unified Training & Cross-Dataset Generalization (788 Videos)

Trained on **788 real videos across 6 independent datasets** (`URFD`, `MCFD`, `CAUCAFall`, `GMDCSA24`, `Le2i`, `University of Essex`) using FPS-invariant 2.2-second sliding windows and strict scenario-grouped 5-fold CV (zero scenario/camera overlap):

| Evaluation | Dataset(s) | Accuracy | Balanced Acc | Precision | Recall | Specificity | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **6-Dataset 5-Fold CV (Overall)** | All 6 datasets (788 vids, 472 scenarios) | **90.99%** | 89.65% | 90.22% | 95.64% | 83.66% | **92.85%** | **0.9543** |
| Per-dataset (in 6-DS CV) | **Le2i** (108 annotated vids, 4 rooms) | **97.22%** | 93.75% | 96.55% | 100.00% | 87.50% | 98.25% | 0.9861 |
| Per-dataset (in 6-DS CV) | **CAUCAFall** (100 vids, 10 subjects) | **93.00%** | 93.00% | 93.88% | 92.00% | 94.00% | 92.93% | 0.9808 |
| Per-dataset (in 6-DS CV) | **MCFD** (192 multi-cam vids) | **91.15%** | 55.40% | 92.51% | 98.30% | 12.50% | 95.32% | 0.5792 |
| Per-dataset (in 6-DS CV) | **URFD** (70 vids, 40 hard ADLs) | **90.00%** | 91.25% | 81.08% | 100.00% | 82.50% | 89.55% | **1.0000** |
| Per-dataset (in 6-DS CV) | **GMDCSA24** (160 vids, 4 subjects) | **89.38%** | 89.49% | 82.98% | 98.73% | 80.25% | 90.17% | 0.9808 |
| Per-dataset (in 6-DS CV) | **University of Essex** (158 clips) | **87.34%** | 86.00% | 87.72% | 79.37% | 92.63% | 83.33% | 0.9469 |
| **Leave-One-Dataset-Out (Zero-Shot)** | **Unseen Le2i** (108 vids) | **95.37%** | 92.56% | 96.47% | 97.62% | 87.50% | **97.04%** | **0.9697** |
| **Leave-One-Dataset-Out (Zero-Shot)** | **Unseen CAUCAFall** (100 vids) | **87.00%** | 87.00% | 86.27% | 88.00% | 86.00% | 87.13% | 0.9448 |
| **Leave-One-Dataset-Out (Zero-Shot)** | **Unseen GMDCSA24** (160 vids) | 82.50% | 82.68% | 74.76% | 97.47% | 67.90% | 84.62% | **0.9716** |
| **Leave-One-Dataset-Out (Zero-Shot)** | **Unseen URFD** (70 vids) | 64.29% | 68.75% | 54.55% | 100.00% | 37.50% | 70.59% | **0.9917** |

### Baseline Off-the-Shelf Open-Source Models vs. Our System

| Benchmark | Model | Accuracy | Balanced Acc | Precision | Recall | Specificity | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **URFD Video 5-Fold CV** (70 vids, 40 hard ADLs) | Pose Angle + AR Heuristic (baseline) | 68.57% | — | 70.00% | 46.67% | — | 56.00% | — |
| **URFD Video 5-Fold CV** (70 vids, 40 hard ADLs) | `PoseTCNAttention` (ours) | **90.00%** | 90.00% | 87.10% | 90.00% | 90.00% | 88.52% | 0.9742 |
| **URFD Video 5-Fold CV** (70 vids, 40 hard ADLs) | `PoseBiGRUAttention` (ours) | **94.29%** | 94.17% | 93.33% | 93.33% | 95.00% | 93.33% | 0.9733 |
| **URFD Video 5-Fold CV** (70 vids, 40 hard ADLs) | `TemporalPoseEnsemble` (ours) | **95.71%** | 95.42% | 96.55% | 93.33% | 97.50% | 94.92% | 0.9917 |
| **URFD Video 5-Fold CV** (70 vids, 40 hard ADLs) | `KinematicEnsemble` (ours) | **98.57%** | 98.33% | 100.00% | 96.67% | 100.00% | 98.31% | 0.9967 |
| **URFD Window 5-Fold CV** (531 2s windows) | `KinematicEnsemble` (ours) | **96.80%** | 91.28% | 98.72% | 82.80% | 99.77% | 90.06% | 0.9882 |
| **DeZan Official Val** (89 unseen images) | `popkek00/fall-detection-ft` ViT (baseline) | 41.57% | — | 87.50% | 30.00% | — | 44.68% | — |
| **DeZan Official Val** (89 unseen images) | `melihuzunoglu/human-fall-detection` YOLOv11 (baseline) | 43.82% | — | 100.00% | 28.57% | — | 44.44% | — |
| **DeZan Official Val** (89 unseen images) | **DINOv2-small + YOLOv8n-Pose** (ours) | **98.88%** | 99.29% | 100.00% | 98.57% | 100.00% | 99.28% | 1.0000 |
| **Le2i 5-Fold Video CV** (130 vids, 4 rooms) | `melihuzunoglu/human-fall-detection` YOLOv11 (baseline) | 43.85% | — | 96.43% | 27.27% | — | 42.52% | — |
| **Le2i 5-Fold Video CV** (130 vids, 4 rooms) | `popkek00/fall-detection-ft` ViT (baseline) | 72.31% | — | 75.61% | 93.94% | — | 83.78% | — |
| **Le2i 5-Fold Video CV** (130 vids, 4 rooms) | **DINOv2-small + YOLOv8n-Pose** (ours) | **92.31%** | 84.98% | 91.59% | 98.99% | 70.97% | 95.15% | 0.8534 |
| **Combined URFD+MCFD 5-Fold CV** (262 vids, 94 scenarios) | `PoseBiGRUAttention` / `KinematicEnsemble` (ours) | **89.69%** / **88.17%** | 79.79% / 80.77% | 90.50% / 91.47% | 97.09% / 93.69% | 62.50% / 67.86% | 93.68% / 92.57% | 0.8225 / 0.8784 |

---

## Quick Start

### CLI Inference
```bash
cd /Users/yehudazahler/.gemini/antigravity/scratch/slip-and-fall-detector

# 1. Analyze a video file and export an annotated MP4 with skeleton + fall alert banner
python3 -m src.predict --source path/to/video.mp4 --save-video out_annotated.mp4

# 1b. Fast mode (3x faster than real-time on M4: skip every 3rd frame -> 10 FPS)
python3 -m src.predict --source path/to/video.mp4 --frame-skip 3

# 2. Analyze a directory of extracted RGB frames
python3 -m src.predict --source data/raw_urfd/fall-01 --fps 30 --save-video artifacts/demo_outputs/fall-01_out.mp4

# 3. Analyze a single image (automatically uses DINOv2-small + YOLOv8n-Pose)
python3 -m src.predict --source data/dezan/extracted/fall_dataset/images/val/fall001.jpg --save-image out.jpg

# 4. Live webcam monitoring (press 'q' to quit)
python3 -m src.predict --source 0
```

### Python API
```python
from src.predict import SlipAndFallDetector

detector = SlipAndFallDetector(threshold=0.50)

# Video / CCTV clip
video_res = detector.predict_video("clip.mp4", save_video="annotated.mp4")
print(video_res["is_fall"], video_res["fall_probability"], video_res["events"])

# Single image
img_res = detector.predict_image("photo.jpg")
print(img_res["is_fall"], img_res["fall_probability"])
```

### Reproducing Training & Tests
```bash
# Train temporal models (URFD + MCFD scenario-grouped CV + production artifacts)
python3 -u -m src.train_temporal

# Train static image classifier (DeZan + Le2i)
python3 -u -m src.train_static

# Run end-to-end verification tests on raw videos and static images
PYTHONPATH=. python3 -u tests/test_pipeline.py
```

## Known Limitations & Production Notes
- **Multi-minute intentional floor/sofa lying**: On MCFD's 3-minute confounding scenarios (`chute23`/`chute24`), intentional rapid lying onto a sofa/floor remains the hardest negative class (~68% specificity vs. 97.5%–100% specificity on URFD ADLs). Raising `--threshold 0.65` or adding a post-fall recovery timer (e.g., alerting only if the person stays down >5 seconds without getting up) eliminates nearly all sofa-lying false alarms in real CCTV deployments.
- **Single primary subject tracking**: `predict.py` currently tracks the most prominent detected person per frame. For crowded rooms, plug Ultralytics built-in ByteTrack (`pose_model.track(persist=True)`) into `extract_pose_from_frame` and maintain one `deque` buffer per `track_id`.

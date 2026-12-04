"""Production CLI & Python API for Open-Source Slip-and-Fall Detection.

Supports:
  1. Video files (.mp4, .avi, .mov, .mkv) -> Temporal Pose Ensemble (YOLOv8n-Pose + BiGRU-Attn + TCN-Attn + Kinematic GBDT)
  2. Frame directories (e.g., URFD RGB folders) -> Temporal Pose Ensemble
  3. Live webcam (--source 0) -> Real-time rolling-buffer Temporal Pose Ensemble
  4. Single static images (.jpg, .png, .webp) -> Static DINOv2-small + YOLOv8n-Pose Classifier

Example CLI usage:
  python3 -m src.predict --source path/to/video.mp4 --save-video out.mp4
  python3 -m src.predict --source path/to/frames_dir --fps 30
  python3 -m src.predict --source path/to/photo.jpg --save-image out.jpg
  python3 -m src.predict --source 0   # live webcam
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
from ultralytics import YOLO

from .data_loader import slice_sliding_windows
from .features import estimate_reference_scale, extract_sequence_features
from .models import PoseBiGRUAttention, PoseTCNAttention
from .train_static import DINOV2_MODEL_ID, extract_static_pose_features

# COCO-17 skeleton connections for annotated visualization
COCO_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def _default_project_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class SlipAndFallDetector:
    """Unified Slip-and-Fall Detector for videos, frame sequences, webcams, and single images."""

    def __init__(
        self,
        artifacts_dir: Optional[str] = None,
        pose_weights: Optional[str] = None,
        threshold: float = 0.50,
        load_static: bool = False,
    ):
        root = _default_project_root()
        self.artifacts_dir = artifacts_dir or os.path.join(root, "artifacts")
        default_pose = os.path.join(root, "pretrained", "yolov8n-pose.pt")
        self.pose_weights = pose_weights or (default_pose if os.path.exists(default_pose) else "yolov8n-pose.pt")
        self.threshold = threshold

        # Load config
        cfg_path = os.path.join(self.artifacts_dir, "temporal_model_config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                self.cfg = json.load(f)
        else:
            self.cfg = {
                "window_len": 64,
                "stride": 16,
                "target_len": 32,
                "ensemble_weights": {"bigru": 0.20, "tcn": 0.30, "kinematic": 0.50},
            }

        self.win_len = int(self.cfg.get("window_len", 64))
        self.stride = int(self.cfg.get("stride", 16))
        self.target_len = int(self.cfg.get("target_len", 32))
        self.weights = self.cfg.get("ensemble_weights", {"bigru": 0.20, "tcn": 0.30, "kinematic": 0.50})

        # Open-source pose backbone (Ultralytics YOLOv8n-pose)
        self.pose_model = YOLO(self.pose_weights)

        # Load trained temporal ensemble (CPU is <2ms per batch and portable everywhere)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.bigru = PoseBiGRUAttention(in_dim=103, hidden_dim=128, num_layers=2, dropout=0.3)
        self.bigru.load_state_dict(
            torch.load(os.path.join(self.artifacts_dir, "pose_bigru_attention.pt"), map_location=self.device)
        )
        self.bigru.to(self.device).eval()

        self.tcn = PoseTCNAttention(in_dim=103, channels=128, dilations=(1, 2, 4, 8), dropout=0.3)
        self.tcn.load_state_dict(
            torch.load(os.path.join(self.artifacts_dir, "pose_tcn_attention.pt"), map_location=self.device)
        )
        self.tcn.to(self.device).eval()

        self.kinematic = joblib.load(os.path.join(self.artifacts_dir, "kinematic_ensemble.joblib"))

        # Lazy-loaded static image detector (DINOv2-small + YOLOv8n-pose)
        self._static_loaded = False
        self._dino_proc = None
        self._dino_model = None
        self._static_clf = None
        if load_static:
            self._ensure_static_loaded()

    def _ensure_static_loaded(self) -> None:
        if self._static_loaded:
            return
        static_dev = torch.device(
            "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._static_dev = static_dev
        self._dino_proc = AutoImageProcessor.from_pretrained(DINOV2_MODEL_ID)
        self._dino_model = AutoModel.from_pretrained(DINOV2_MODEL_ID).to(static_dev).eval()
        self._static_clf = joblib.load(os.path.join(self.artifacts_dir, "static_dinov2_pose_clf.joblib"))
        self._static_loaded = True

    def extract_pose_from_frame(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Run YOLOv8n-pose on one BGR frame; return primary person (17, 3) keypoints and bbox xyxy."""
        res = self.pose_model.predict(frame_bgr, imgsz=640, conf=0.25, verbose=False)[0]
        if res.keypoints is None or len(res.keypoints.data) == 0:
            return np.zeros((17, 3), dtype=np.float32), None
        kpts_all = res.keypoints.data.cpu().numpy()  # (N, 17, 3)
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else None
        # Select highest-confidence / largest person
        if len(kpts_all) == 1:
            return kpts_all[0].astype(np.float32), (boxes[0] if boxes is not None else None)
        best_i = 0
        best_s = -1.0
        for i in range(len(kpts_all)):
            area = 0.0
            if boxes is not None and i < len(boxes):
                x1, y1, x2, y2 = boxes[i]
                area = max(0.0, float((x2 - x1) * (y2 - y1)))
            sc = area * (0.5 + float(kpts_all[i, :, 2].mean()))
            if sc > best_s:
                best_s = sc
                best_i = i
        return kpts_all[best_i].astype(np.float32), (boxes[best_i] if boxes is not None else None)

    def score_keypoint_windows(
        self,
        kpts: np.ndarray,
        fps: float = 30.0,
        stride: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Score a (T, 17, 3) keypoint trajectory with the Temporal Pose Ensemble (FPS-invariant)."""
        s_ref, floor_y, _ = estimate_reference_scale(kpts)
        win_sec = float(self.cfg.get("window_sec", 2.2))
        stride_sec = float(self.cfg.get("stride_sec", 0.55))
        eff_fps = max(5.0, float(fps))
        win_len = max(8, int(round(win_sec * eff_fps)))
        if stride is not None:
            st = stride
        else:
            eff_st_sec = stride_sec * 1.4 if (len(kpts) / eff_fps) > 20.0 else stride_sec
            st = max(2, int(round(eff_st_sec * eff_fps)))
        wins = slice_sliding_windows(kpts, win_len=win_len, stride=st, min_vis_frac=0.45)

        seqs, tabs = [], []
        for _, _, w in wins:
            sq, tb = extract_sequence_features(w, target_len=self.target_len, s_ref=s_ref, floor_y=floor_y)
            seqs.append(sq)
            tabs.append(tb)

        X_seq = np.stack(seqs, axis=0)
        X_tab = np.stack(tabs, axis=0)

        with torch.no_grad():
            xt = torch.from_numpy(X_seq).to(self.device)
            p_bigru = torch.sigmoid(self.bigru(xt)).cpu().numpy()
            p_tcn = torch.sigmoid(self.tcn(xt)).cpu().numpy()
        p_kin = self.kinematic.predict_proba(X_tab)

        wb = float(self.weights.get("bigru", 0.20))
        wt = float(self.weights.get("tcn", 0.30))
        wk = float(self.weights.get("kinematic", 0.50))
        p_ens = wb * p_bigru + wt * p_tcn + wk * p_kin

        if len(p_ens) == 1:
            video_prob = float(p_ens[0])
            peak_idx = 0
        else:
            pair_means = 0.5 * (p_ens[:-1] + p_ens[1:])
            peak_pair = int(np.argmax(pair_means))
            video_prob = float(pair_means[peak_pair])
            peak_idx = peak_pair if p_ens[peak_pair] >= p_ens[peak_pair + 1] else peak_pair + 1

        # Build per-window timeline & detected fall intervals
        timeline = []
        events = []
        in_event = False
        ev_start = 0.0
        ev_peak = 0.0
        for idx, ((s_f, e_f, _), pr) in enumerate(zip(wins, p_ens)):
            t_s, t_e = round(s_f / fps, 2), round(e_f / fps, 2)
            timeline.append({
                "window_idx": idx,
                "start_frame": int(s_f),
                "end_frame": int(e_f),
                "start_sec": t_s,
                "end_sec": t_e,
                "fall_prob": round(float(pr), 4),
                "bigru_prob": round(float(p_bigru[idx]), 4),
                "tcn_prob": round(float(p_tcn[idx]), 4),
                "kinematic_prob": round(float(p_kin[idx]), 4),
            })
            if pr >= self.threshold:
                if not in_event:
                    in_event = True
                    ev_start = t_s
                    ev_peak = float(pr)
                else:
                    ev_peak = max(ev_peak, float(pr))
            elif in_event:
                events.append({"start_sec": ev_start, "end_sec": t_s, "peak_prob": round(ev_peak, 4)})
                in_event = False
        if in_event:
            events.append({"start_sec": ev_start, "end_sec": round(wins[-1][1] / fps, 2), "peak_prob": round(ev_peak, 4)})

        return {
            "is_fall": bool(video_prob >= self.threshold),
            "fall_probability": round(video_prob, 4),
            "threshold": self.threshold,
            "num_frames": int(len(kpts)),
            "fps": float(fps),
            "num_windows": len(wins),
            "peak_window": timeline[peak_idx] if timeline else None,
            "events": events if video_prob >= self.threshold else [],
            "timeline": timeline,
        }

    def predict_video(
        self,
        source: str,
        fps: Optional[float] = None,
        frame_skip: int = 1,
        save_video: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run end-to-end pose extraction + temporal fall detection on a video file or frame folder."""
        t0 = time.time()
        frame_skip = max(1, int(frame_skip))
        frames_bgr: List[np.ndarray] = []
        kpts_list: List[np.ndarray] = []
        boxes_list: List[Optional[np.ndarray]] = []

        if os.path.isdir(source):
            img_paths = sorted(
                p for p in glob.glob(os.path.join(source, "**", "*"), recursive=True)
                if os.path.splitext(p)[1].lower() in IMAGE_EXTS
            )
            if not img_paths:
                raise FileNotFoundError(f"No images found in directory: {source}")
            raw_fps = float(fps or 30.0)
            for idx, p in enumerate(img_paths):
                if idx % frame_skip != 0:
                    continue
                fr = cv2.imread(p)
                if fr is None:
                    continue
                kp, bx = self.extract_pose_from_frame(fr)
                kpts_list.append(kp)
                boxes_list.append(bx)
                if save_video:
                    frames_bgr.append(fr)
        else:
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                raise FileNotFoundError(f"Could not open video: {source}")
            raw_fps = float(fps or cap.get(cv2.CAP_PROP_FPS) or 30.0)
            idx = 0
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                if idx % frame_skip == 0:
                    kp, bx = self.extract_pose_from_frame(fr)
                    kpts_list.append(kp)
                    boxes_list.append(bx)
                    if save_video:
                        frames_bgr.append(fr)
                idx += 1
            cap.release()

        eff_fps = raw_fps / float(frame_skip)
        kpts_arr = np.stack(kpts_list, axis=0)
        result = self.score_keypoint_windows(kpts_arr, fps=eff_fps)
        elapsed = time.time() - t0
        result["mode"] = "temporal_video"
        result["source"] = source
        result["frame_skip"] = frame_skip
        result["inference_seconds"] = round(elapsed, 3)
        result["processing_fps"] = round((len(kpts_arr) * frame_skip) / max(elapsed, 1e-6), 2)

        if save_video and frames_bgr:
            self._render_annotated_video(frames_bgr, kpts_arr, boxes_list, result, save_video, eff_fps)
            result["saved_video"] = save_video

        return result

    def predict_image(
        self,
        image_path: str,
        save_image: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run Static Vision+Pose fall detection (DINOv2-small + YOLOv8n-pose) on a single photo."""
        t0 = time.time()
        self._ensure_static_loaded()

        img = Image.open(image_path).convert("RGB")
        with torch.no_grad():
            inputs = self._dino_proc(images=img, return_tensors="pt").to(self._static_dev)
            out = self._dino_model(**inputs).last_hidden_state
            emb = torch.cat([out[:, 0, :], out[:, 1:, :].mean(dim=1)], dim=-1)
            emb = torch.nn.functional.normalize(emb, p=2, dim=-1).cpu().numpy()[0]

        pose_feat = extract_static_pose_features(self.pose_model, image_path)
        X = np.concatenate([emb, pose_feat], axis=0)[None, :].astype(np.float32)
        prob = float(self._static_clf.predict_proba(X)[0])
        is_fall = bool(prob >= self.threshold)

        result = {
            "mode": "static_image",
            "source": image_path,
            "is_fall": is_fall,
            "fall_probability": round(prob, 4),
            "threshold": self.threshold,
            "person_detected": bool(pose_feat[0] > 0.5),
            "inference_seconds": round(time.time() - t0, 3),
        }

        if save_image:
            fr = cv2.imread(image_path)
            if fr is not None:
                kp, bx = self.extract_pose_from_frame(fr)
                vis = _draw_overlay(fr, kp, bx, prob, is_fall)
                os.makedirs(os.path.dirname(os.path.abspath(save_image)), exist_ok=True)
                cv2.imwrite(save_image, vis)
                result["saved_image"] = save_image
        return result

    def run_webcam(self, camera_index: int = 0) -> None:
        """Real-time live webcam slip-and-fall monitoring with rolling 64-frame buffer."""
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open webcam index {camera_index}")
        buf: deque[np.ndarray] = deque(maxlen=self.win_len)
        prob_hist: deque[float] = deque(maxlen=2)
        frame_count = 0
        cur_prob = 0.0

        print("Live Slip-and-Fall Monitor started. Press 'q' to quit.")
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            kp, bx = self.extract_pose_from_frame(fr)
            buf.append(kp)
            frame_count += 1

            if len(buf) >= 24 and frame_count % 6 == 0:
                k_arr = np.stack(list(buf), axis=0)
                s_ref, fy, _ = estimate_reference_scale(k_arr)
                sq, tb = extract_sequence_features(k_arr, target_len=self.target_len, s_ref=s_ref, floor_y=fy)
                with torch.no_grad():
                    xt = torch.from_numpy(sq[None]).to(self.device)
                    pb = float(torch.sigmoid(self.bigru(xt)).item())
                    pt = float(torch.sigmoid(self.tcn(xt)).item())
                pk = float(self.kinematic.predict_proba(tb[None])[0])
                p = (
                    float(self.weights.get("bigru", 0.20)) * pb
                    + float(self.weights.get("tcn", 0.30)) * pt
                    + float(self.weights.get("kinematic", 0.50)) * pk
                )
                prob_hist.append(p)
                cur_prob = float(np.mean(prob_hist))

            is_fall = cur_prob >= self.threshold
            vis = _draw_overlay(fr, kp, bx, cur_prob, is_fall)
            cv2.imshow("Slip & Fall Detector (press q to quit)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()

    def _render_annotated_video(
        self,
        frames_bgr: List[np.ndarray],
        kpts_arr: np.ndarray,
        boxes_list: List[Optional[np.ndarray]],
        result: Dict[str, Any],
        out_path: str,
        fps: float,
    ) -> None:
        h, w = frames_bgr[0].shape[:2]
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

        # Map window probabilities smoothly onto per-frame probabilities
        frame_probs = np.zeros(len(frames_bgr), dtype=np.float32)
        for win in result["timeline"]:
            sf, ef, pr = win["start_frame"], win["end_frame"], win["fall_prob"]
            frame_probs[sf:ef] = np.maximum(frame_probs[sf:ef], pr)

        for i, fr in enumerate(frames_bgr):
            p = float(frame_probs[i])
            vis = _draw_overlay(fr, kpts_arr[i], boxes_list[i], p, p >= self.threshold)
            writer.write(vis)
        writer.release()


def _draw_overlay(
    frame_bgr: np.ndarray,
    kpts: np.ndarray,
    bbox: Optional[np.ndarray],
    prob: float,
    is_fall: bool,
) -> np.ndarray:
    vis = frame_bgr.copy()
    color = (0, 0, 255) if is_fall else (0, 200, 80)

    # Draw bounding box
    if bbox is not None:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

    # Draw COCO-17 skeleton
    for i, j in COCO_SKELETON:
        if kpts[i, 2] > 0.25 and kpts[j, 2] > 0.25:
            p1 = (int(kpts[i, 0]), int(kpts[i, 1]))
            p2 = (int(kpts[j, 0]), int(kpts[j, 1]))
            cv2.line(vis, p1, p2, (255, 220, 40), 2)
    for j in range(17):
        if kpts[j, 2] > 0.25:
            cv2.circle(vis, (int(kpts[j, 0]), int(kpts[j, 1])), 3, color, -1)

    # Draw status banner
    label = f"FALL DETECTED ({prob*100:.1f}%)" if is_fall else f"NORMAL ({prob*100:.1f}%)"
    cv2.rectangle(vis, (10, 10), (340, 52), (20, 20, 20), -1)
    cv2.rectangle(vis, (10, 10), (340, 52), color, 2)
    cv2.putText(vis, label, (22, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
    return vis


def main() -> None:
    parser = argparse.ArgumentParser(description="Open-Source Slip-and-Fall Detection CLI")
    parser.add_argument("--source", required=True, help="Video path, image path, frame folder, or webcam index (0)")
    parser.add_argument("--threshold", type=float, default=0.50, help="Fall alert probability threshold (default: 0.50)")
    parser.add_argument("--fps", type=float, default=None, help="Override FPS for frame directories")
    parser.add_argument("--frame-skip", type=int, default=1, help="Process every Nth frame (e.g. 2=15fps, 3=10fps)")
    parser.add_argument("--save-video", type=str, default=None, help="Optional output path for annotated .mp4")
    parser.add_argument("--save-image", type=str, default=None, help="Optional output path for annotated image")
    parser.add_argument("--json-out", type=str, default=None, help="Optional JSON path to save predictions")
    args = parser.parse_args()

    detector = SlipAndFallDetector(threshold=args.threshold)

    if args.source.isdigit():
        detector.run_webcam(int(args.source))
        return

    ext = os.path.splitext(args.source)[1].lower()
    if os.path.isfile(args.source) and ext in IMAGE_EXTS:
        res = detector.predict_image(args.source, save_image=args.save_image)
    else:
        res = detector.predict_video(args.source, fps=args.fps, frame_skip=args.frame_skip, save_video=args.save_video)

    print(json.dumps({k: v for k, v in res.items() if k != "timeline"}, indent=2))
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()

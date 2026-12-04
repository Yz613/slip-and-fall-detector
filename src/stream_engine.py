"""Architecture-Agnostic Production Stream Engine (100% Apache-2.0).

Runs identically on a Cloud GPU server or a local Edge box:
  - Apache-2.0 RTMPose + YOLOX ONNX multi-person pose extraction
  - Multi-person IoU/centroid Hungarian tracking with per-track 2.2s keypoint ring buffers
  - Motion gating (skips pose inference on static scenes for 3-5x compute savings)
  - Configurable normalized exclusion-zone polygons (beds/couches/chairs)
  - Two-tier post-fall dwell alerting (SLIP / NEAR_MISS vs. CRITICAL_FALL)
  - RTSP / video / frame-dir / webcam ingestion with auto-reconnect & 15s RAM clip ring buffer
"""

from __future__ import annotations

import glob
import os
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .features import estimate_reference_scale, extract_sequence_features
from .pose_backbone import PersonDetection, RTMPoseBackbone
from .predict import COCO_SKELETON, IMAGE_EXTS, SlipAndFallDetector


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between (M, 4) and (N, 4) xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    xa1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    ya1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xa2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    ya2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    area_a = np.maximum(1.0, (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1]))
    area_b = np.maximum(1.0, (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1]))
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)


def point_in_exclusion_zones(
    x_norm: float,
    y_norm: float,
    zones: List[Dict[str, Any]],
) -> Optional[str]:
    """Check if normalized point (x_norm, y_norm) in [0, 1]^2 lies inside any exclusion polygon."""
    for z in zones:
        pts = z.get("points") or []
        if len(pts) < 3:
            continue
        poly = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
        if cv2.pointPolygonTest(poly, (float(x_norm), float(y_norm)), False) >= 0:
            return str(z.get("name", "Exclusion Zone"))
    return None


class MotionGate:
    """Lightweight grayscale frame-diff motion detector to skip pose inference on static scenes."""

    def __init__(self, pixel_diff_thresh: int = 20, min_changed_ratio: float = 0.004, hold_frames: int = 12):
        self.pixel_diff_thresh = pixel_diff_thresh
        self.min_changed_ratio = min_changed_ratio
        self.hold_frames = hold_frames
        self._prev_gray: Optional[np.ndarray] = None
        self._cooldown = 0

    def has_motion(self, frame_bgr: np.ndarray) -> bool:
        small = cv2.resize(frame_bgr, (160, 120), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self._prev_gray is None:
            self._prev_gray = gray
            self._cooldown = self.hold_frames
            return True
        diff = cv2.absdiff(self._prev_gray, gray)
        self._prev_gray = gray
        changed = float((diff >= self.pixel_diff_thresh).mean())
        if changed >= self.min_changed_ratio:
            self._cooldown = self.hold_frames
            return True
        if self._cooldown > 0:
            self._cooldown -= 1
            return True
        return False


@dataclass
class PersonTrack:
    track_id: int
    bbox: np.ndarray
    keypoints: np.ndarray
    kpt_buffer: deque = field(default_factory=lambda: deque(maxlen=40))
    prob_history: deque = field(default_factory=lambda: deque(maxlen=2))
    current_prob: float = 0.0
    ref_scale: float = 0.0
    ref_floor_y: float = 0.0
    missed_frames: int = 0
    seen_frames: int = 0
    # Two-tier fall state machine
    fall_active: bool = False
    fall_start_ts: float = 0.0
    peak_prob: float = 0.0
    near_miss_emitted: bool = False
    critical_emitted: bool = False
    last_alert_ts: float = 0.0
    in_exclusion_zone: Optional[str] = None


class MultiPersonTracker:
    """IoU + normalized-centroid Hungarian multi-person tracker (100% Apache/BSD)."""

    def __init__(self, win_len: int = 22, max_missed: int = 20, iou_thresh: float = 0.20):
        self.win_len = max(12, win_len)
        self.max_missed = max_missed
        self.iou_thresh = iou_thresh
        self._next_id = 1
        self.tracks: Dict[int, PersonTrack] = {}

    def update(self, detections: List[PersonDetection], frame_shape: Tuple[int, int]) -> List[PersonTrack]:
        h_img, w_img = frame_shape
        diag = float(np.hypot(w_img, h_img)) + 1e-6

        track_ids = list(self.tracks.keys())
        if not track_ids:
            for d in detections:
                self._create_track(d)
            return list(self.tracks.values())

        if not detections:
            for tid in track_ids:
                self.tracks[tid].missed_frames += 1
            self._prune()
            return list(self.tracks.values())

        t_boxes = np.stack([self.tracks[tid].bbox for tid in track_ids], axis=0)
        d_boxes = np.stack([d.bbox for d in detections], axis=0)
        ious = compute_iou_matrix(t_boxes, d_boxes)

        # Blend IoU with centroid proximity (handles rapid falls where bbox shifts quickly!)
        t_c = np.stack([(t_boxes[:, 0] + t_boxes[:, 2]) * 0.5, (t_boxes[:, 1] + t_boxes[:, 3]) * 0.5], axis=1)
        d_c = np.stack([(d_boxes[:, 0] + d_boxes[:, 2]) * 0.5, (d_boxes[:, 1] + d_boxes[:, 3]) * 0.5], axis=1)
        dists = np.linalg.norm(t_c[:, None, :] - d_c[None, :, :], axis=-1) / diag
        cost = (1.0 - ious) * 0.65 + np.clip(dists * 2.5, 0.0, 1.0) * 0.35

        row_idx, col_idx = linear_sum_assignment(cost)
        matched_t, matched_d = set(), set()
        for r, c in zip(row_idx, col_idx):
            if ious[r, c] >= self.iou_thresh or dists[r, c] <= 0.18:
                tid = track_ids[r]
                det = detections[c]
                tr = self.tracks[tid]
                tr.bbox = det.bbox
                tr.keypoints = det.keypoints
                tr.kpt_buffer.append(det.keypoints)
                tr.missed_frames = 0
                tr.seen_frames += 1
                matched_t.add(tid)
                matched_d.add(c)

        for tid in track_ids:
            if tid not in matched_t:
                self.tracks[tid].missed_frames += 1
        for ci, det in enumerate(detections):
            if ci not in matched_d:
                self._create_track(det)

        self._prune()
        return list(self.tracks.values())

    def _create_track(self, det: PersonDetection) -> None:
        tid = self._next_id
        self._next_id += 1
        buf = deque(maxlen=self.win_len)
        buf.append(det.keypoints)
        self.tracks[tid] = PersonTrack(
            track_id=tid,
            bbox=det.bbox,
            keypoints=det.keypoints,
            kpt_buffer=buf,
            seen_frames=1,
        )

    def _prune(self) -> None:
        dead = [tid for tid, tr in self.tracks.items() if tr.missed_frames > self.max_missed]
        for tid in dead:
            del self.tracks[tid]


class FallStreamProcessor:
    """Core per-camera frame processor combining motion gate, RTMPose, tracking, zones, and 2-tier alerting."""

    def __init__(
        self,
        detector: SlipAndFallDetector,
        target_fps: float = 10.0,
        threshold: float = 0.60,
        critical_dwell_sec: float = 5.0,
        cooldown_sec: float = 25.0,
        enable_motion_gate: bool = True,
        exclusion_zones: Optional[List[Dict[str, Any]]] = None,
        clip_buffer_sec: float = 15.0,
    ):
        self.detector = detector
        self.target_fps = max(5.0, float(target_fps))
        self.threshold = float(threshold)
        self.critical_dwell_sec = float(critical_dwell_sec)
        self.cooldown_sec = float(cooldown_sec)
        self.enable_motion_gate = enable_motion_gate
        self.exclusion_zones = exclusion_zones or []

        win_len = max(12, int(round(2.2 * self.target_fps)))
        self.tracker = MultiPersonTracker(win_len=win_len, max_missed=int(2.0 * self.target_fps))
        self.motion_gate = MotionGate()
        self.clip_buffer: deque[np.ndarray] = deque(maxlen=max(30, int(round(clip_buffer_sec * self.target_fps))))

        self.frame_idx = 0
        self.frames_skipped_motion = 0
        self.score_interval = max(1, int(round(0.20 * self.target_fps)))

    def _score_track(self, track: PersonTrack) -> float:
        k_arr = np.stack(list(track.kpt_buffer), axis=0)
        est_s, est_fy, _ = estimate_reference_scale(k_arr)
        # Preserve the track's true upright scale & floor level across its lifetime
        track.ref_scale = max(track.ref_scale * 0.995, est_s) if track.ref_scale > 0 else est_s
        track.ref_floor_y = max(track.ref_floor_y * 0.995, est_fy) if track.ref_floor_y > 0 else est_fy
        sq, tb = extract_sequence_features(
            k_arr, target_len=self.detector.target_len, s_ref=track.ref_scale, floor_y=track.ref_floor_y
        )
        with torch.no_grad():
            xt = torch.from_numpy(sq[None]).to(self.detector.device)
            pb = float(torch.sigmoid(self.detector.bigru(xt)).item())
            pt = float(torch.sigmoid(self.detector.tcn(xt)).item())
        pk = float(self.detector.kinematic.predict_proba(tb[None])[0])
        w = self.detector.weights
        p = (
            float(w.get("bigru", 0.25)) * pb
            + float(w.get("tcn", 0.30)) * pt
            + float(w.get("kinematic", 0.45)) * pk
        )
        track.prob_history.append(p)
        track.current_prob = float(np.mean(track.prob_history))
        return track.current_prob

    @staticmethod
    def _is_prone_posture(track: PersonTrack) -> bool:
        x1, y1, x2, y2 = track.bbox
        bw = max(float(x2 - x1), 1.0)
        bh = max(float(y2 - y1), 1.0)
        return (bh / bw) < 1.15

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp: Optional[float] = None,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Process one frame at target_fps; return (annotated_frame, list_of_triggered_alerts)."""
        now = float(timestamp if timestamp is not None else time.time())
        self.frame_idx += 1
        h_img, w_img = frame_bgr.shape[:2]

        # Check motion gate (never gate if a track is currently in an active fall!)
        any_active_fall = any(tr.fall_active for tr in self.tracker.tracks.values())
        if self.enable_motion_gate and not any_active_fall and not self.motion_gate.has_motion(frame_bgr):
            self.frames_skipped_motion += 1
            vis = self._draw_scene(frame_bgr, [], motion_idle=True)
            self.clip_buffer.append(vis)
            return vis, []

        detections = self.detector.pose_model.detect_people(frame_bgr)
        tracks = self.tracker.update(detections, (h_img, w_img))

        alerts: List[Dict[str, Any]] = []
        min_buf = max(8, int(round(0.9 * self.target_fps)))

        for tr in tracks:
            if tr.missed_frames > 0:
                continue
            # Check exclusion zone using hip/bbox centroid
            cx_n = float(0.5 * (tr.bbox[0] + tr.bbox[2])) / max(float(w_img), 1.0)
            cy_n = float(0.5 * (tr.bbox[1] + tr.bbox[3])) / max(float(h_img), 1.0)
            tr.in_exclusion_zone = point_in_exclusion_zones(cx_n, cy_n, self.exclusion_zones)

            if len(tr.kpt_buffer) >= min_buf and (self.frame_idx % self.score_interval == 0):
                self._score_track(tr)

            if tr.in_exclusion_zone is not None:
                tr.fall_active = False
                continue

            # Two-tier fall state machine
            is_down_signal = (tr.current_prob >= self.threshold) or (tr.fall_active and self._is_prone_posture(tr))
            if not tr.fall_active and tr.current_prob >= self.threshold:
                tr.fall_active = True
                tr.fall_start_ts = now
                tr.peak_prob = tr.current_prob
                tr.near_miss_emitted = False
                tr.critical_emitted = False
            elif tr.fall_active:
                tr.peak_prob = max(tr.peak_prob, tr.current_prob)
                dwell = now - tr.fall_start_ts
                if is_down_signal:
                    # Escalate to Tier 2 CRITICAL_FALL once prone >= critical_dwell_sec
                    if dwell >= self.critical_dwell_sec and not tr.critical_emitted and (now - tr.last_alert_ts) >= self.cooldown_sec:
                        tr.critical_emitted = True
                        tr.last_alert_ts = now
                        alerts.append({
                            "tier": "CRITICAL_FALL",
                            "track_id": tr.track_id,
                            "probability": round(tr.peak_prob, 4),
                            "dwell_seconds": round(dwell, 2),
                            "timestamp": now,
                        })
                else:
                    # Person recovered upright! If they were down briefly, log Tier 1 SLIP/NEAR_MISS
                    if not tr.critical_emitted and not tr.near_miss_emitted and (now - tr.last_alert_ts) >= self.cooldown_sec:
                        tr.near_miss_emitted = True
                        tr.last_alert_ts = now
                        alerts.append({
                            "tier": "NEAR_MISS",
                            "track_id": tr.track_id,
                            "probability": round(tr.peak_prob, 4),
                            "dwell_seconds": round(dwell, 2),
                            "timestamp": now,
                        })
                    tr.fall_active = False

        vis = self._draw_scene(frame_bgr, tracks, motion_idle=False)
        self.clip_buffer.append(vis)
        return vis, alerts

    def flush_active_falls(self, timestamp: Optional[float] = None) -> List[Dict[str, Any]]:
        """Flush any active fall at end-of-clip (for short offline videos that end before dwell_sec)."""
        now = float(timestamp if timestamp is not None else time.time())
        alerts = []
        for tr in self.tracker.tracks.values():
            if tr.fall_active and not tr.critical_emitted and not tr.near_miss_emitted:
                dwell = max(0.5, now - tr.fall_start_ts)
                tier = "CRITICAL_FALL" if dwell >= self.critical_dwell_sec else "NEAR_MISS"
                tr.near_miss_emitted = True
                alerts.append({
                    "tier": tier,
                    "track_id": tr.track_id,
                    "probability": round(tr.peak_prob, 4),
                    "dwell_seconds": round(dwell, 2),
                    "timestamp": now,
                })
        return alerts

    def export_clip_snapshot(self, out_mp4: str, out_jpg: str) -> bool:
        """Save the rolling 15-second RAM buffer to MP4 + latest frame JPEG."""
        frames = list(self.clip_buffer)
        if not frames:
            return False
        os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
        os.makedirs(os.path.dirname(os.path.abspath(out_jpg)), exist_ok=True)
        h, w = frames[0].shape[:2]
        # Try H.264/avc1 first for native browser playback, fall back to mp4v
        writer = None
        for codec in ("avc1", "mp4v"):
            fourcc = cv2.VideoWriter_fourcc(*codec)
            wr = cv2.VideoWriter(out_mp4, fourcc, self.target_fps, (w, h))
            if wr.isOpened():
                writer = wr
                break
        if writer is None:
            return False
        for fr in frames:
            writer.write(fr)
        writer.release()
        cv2.imwrite(out_jpg, frames[-1])
        return True

    def _draw_scene(
        self,
        frame_bgr: np.ndarray,
        tracks: List[PersonTrack],
        motion_idle: bool = False,
    ) -> np.ndarray:
        vis = frame_bgr.copy()
        h_img, w_img = vis.shape[:2]

        # Draw exclusion zones (semi-transparent amber overlay)
        if self.exclusion_zones:
            overlay = vis.copy()
            for z in self.exclusion_zones:
                pts = z.get("points") or []
                if len(pts) >= 3:
                    px_pts = np.array([[int(p[0] * w_img), int(p[1] * h_img)] for p in pts], dtype=np.int32)
                    cv2.fillPoly(overlay, [px_pts], (0, 165, 255))
                    cv2.polylines(vis, [px_pts], True, (0, 165, 255), 2)
            cv2.addWeighted(overlay, 0.20, vis, 0.80, 0, vis)

        for tr in tracks:
            if tr.missed_frames > 0:
                continue
            x1, y1, x2, y2 = [int(v) for v in tr.bbox]
            if tr.in_exclusion_zone:
                color = (0, 165, 255)
                tag = f"ID {tr.track_id} [EXCLUDED]"
            elif tr.critical_emitted:
                color = (0, 0, 255)
                tag = f"ID {tr.track_id} CRITICAL FALL ({tr.current_prob*100:.0f}%)"
            elif tr.fall_active:
                color = (0, 120, 255)
                tag = f"ID {tr.track_id} SLIP/FALL ({tr.current_prob*100:.0f}%)"
            else:
                color = (0, 210, 90)
                tag = f"ID {tr.track_id} OK ({tr.current_prob*100:.0f}%)"

            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis, tag, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

            kpts = tr.keypoints
            for i, j in COCO_SKELETON:
                if kpts[i, 2] > 0.25 and kpts[j, 2] > 0.25:
                    cv2.line(vis, (int(kpts[i, 0]), int(kpts[i, 1])), (int(kpts[j, 0]), int(kpts[j, 1])), (255, 220, 40), 2)
            for j in range(17):
                if kpts[j, 2] > 0.25:
                    cv2.circle(vis, (int(kpts[j, 0]), int(kpts[j, 1])), 3, color, -1)

        status = "IDLE (MOTION GATED)" if motion_idle else f"ACTIVE | TRACKS: {sum(1 for t in tracks if t.missed_frames == 0)}"
        cv2.rectangle(vis, (8, 8), (285, 36), (18, 22, 30), -1)
        cv2.putText(vis, status, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 230, 240), 1, cv2.LINE_AA)
        return vis


class CameraWorker:
    """Managed background worker thread for a single RTSP/video/webcam camera."""

    def __init__(
        self,
        camera_id: str,
        org_id: str,
        site_id: str,
        name: str,
        source_url: str,
        detector: SlipAndFallDetector,
        clips_dir: str,
        on_incident: Callable[[Dict[str, Any]], None],
        threshold: float = 0.60,
        critical_dwell_sec: float = 5.0,
        target_fps: float = 10.0,
        enable_motion_gate: bool = True,
        exclusion_zones: Optional[List[Dict[str, Any]]] = None,
        loop_file: bool = True,
    ):
        self.camera_id = camera_id
        self.org_id = org_id
        self.site_id = site_id
        self.name = name
        self.source_url = source_url
        self.clips_dir = clips_dir
        self.on_incident = on_incident
        self.loop_file = loop_file

        self.processor = FallStreamProcessor(
            detector=detector,
            target_fps=target_fps,
            threshold=threshold,
            critical_dwell_sec=critical_dwell_sec,
            enable_motion_gate=enable_motion_gate,
            exclusion_zones=exclusion_zones,
        )

        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self.status: str = "STOPPED"
        self.last_heartbeat: float = 0.0
        self.error_msg: Optional[str] = None

    def update_config(
        self,
        threshold: Optional[float] = None,
        critical_dwell_sec: Optional[float] = None,
        exclusion_zones: Optional[List[Dict[str, Any]]] = None,
        enable_motion_gate: Optional[bool] = None,
    ) -> None:
        with self._lock:
            if threshold is not None:
                self.processor.threshold = float(threshold)
            if critical_dwell_sec is not None:
                self.processor.critical_dwell_sec = float(critical_dwell_sec)
            if exclusion_zones is not None:
                self.processor.exclusion_zones = exclusion_zones
            if enable_motion_gate is not None:
                self.processor.enable_motion_gate = bool(enable_motion_gate)

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def get_stats(self) -> Dict[str, Any]:
        total = max(1, self.processor.frame_idx)
        return {
            "camera_id": self.camera_id,
            "status": self.status,
            "last_heartbeat": self.last_heartbeat,
            "frames_processed": self.processor.frame_idx,
            "frames_motion_skipped": self.processor.frames_skipped_motion,
            "motion_savings_pct": round(100.0 * self.processor.frames_skipped_motion / total, 1),
            "active_tracks": sum(1 for t in self.processor.tracker.tracks.values() if t.missed_frames == 0),
            "error": self.error_msg,
        }

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run_loop, name=f"cam-{self.camera_id}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self.status = "STOPPED"

    def _emit_alerts(self, alerts: List[Dict[str, Any]]) -> None:
        for al in alerts:
            inc_id = f"inc_{uuid.uuid4().hex[:12]}"
            mp4_path = os.path.join(self.clips_dir, f"{inc_id}.mp4")
            jpg_path = os.path.join(self.clips_dir, f"{inc_id}.jpg")
            saved = self.processor.export_clip_snapshot(mp4_path, jpg_path)
            payload = {
                "id": inc_id,
                "org_id": self.org_id,
                "site_id": self.site_id,
                "camera_id": self.camera_id,
                "camera_name": self.name,
                "tier": al["tier"],
                "track_id": al["track_id"],
                "probability": al["probability"],
                "dwell_seconds": al["dwell_seconds"],
                "timestamp": al["timestamp"],
                "clip_path": f"/clips/{inc_id}.mp4" if saved else None,
                "thumb_path": f"/clips/{inc_id}.jpg" if saved else None,
            }
            try:
                self.on_incident(payload)
            except Exception:
                pass

    def _run_loop(self) -> None:
        backoff = 1.0
        while not self._stop_evt.is_set():
            src = self.source_url
            if os.path.isdir(src):
                self._run_frame_dir(src)
                if not self.loop_file:
                    break
                continue

            cap_src: Any = int(src) if src.isdigit() else src
            cap = cv2.VideoCapture(cap_src)
            if not cap.isOpened():
                self.status = "RECONNECTING"
                self.error_msg = f"Cannot open source: {src}"
                time.sleep(min(backoff, 15.0))
                backoff = min(backoff * 2.0, 15.0)
                continue

            backoff = 1.0
            self.status = "ONLINE"
            self.error_msg = None
            raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if raw_fps <= 1.0 or raw_fps > 120.0:
                raw_fps = 30.0
            skip = max(1, int(round(raw_fps / self.processor.target_fps)))
            is_local_file = os.path.isfile(src)
            step_interval = 1.0 / self.processor.target_fps
            raw_idx = 0

            while not self._stop_evt.is_set():
                t_start = time.time()
                ok, fr = cap.read()
                if not ok:
                    if is_local_file:
                        self._emit_alerts(self.processor.flush_active_falls())
                        if self.loop_file:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                    break
                if raw_idx % skip == 0:
                    with self._lock:
                        vis, alerts = self.processor.process_frame(fr)
                    ok_jpg, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok_jpg:
                        with self._lock:
                            self._latest_jpeg = buf.tobytes()
                    self.last_heartbeat = time.time()
                    if alerts:
                        self._emit_alerts(alerts)
                    if is_local_file:
                        sleep_for = step_interval - (time.time() - t_start)
                        if sleep_for > 0:
                            time.sleep(sleep_for)
                raw_idx += 1

            cap.release()
            if is_local_file and not self.loop_file:
                self.status = "STOPPED"
                break
            if not self._stop_evt.is_set():
                self.status = "RECONNECTING"
                time.sleep(1.5)

    def _run_frame_dir(self, folder: str) -> None:
        imgs = sorted(
            p for p in glob.glob(os.path.join(folder, "**", "*"), recursive=True)
            if os.path.splitext(p)[1].lower() in IMAGE_EXTS
        )
        if not imgs:
            self.status = "ERROR"
            self.error_msg = f"No images in {folder}"
            time.sleep(2.0)
            return
        self.status = "ONLINE"
        self.error_msg = None
        skip = max(1, int(round(30.0 / self.processor.target_fps)))
        step_interval = 1.0 / self.processor.target_fps
        for p in imgs[::skip]:
            if self._stop_evt.is_set():
                break
            t0 = time.time()
            fr = cv2.imread(p)
            if fr is None:
                continue
            with self._lock:
                vis, alerts = self.processor.process_frame(fr)
            ok_jpg, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok_jpg:
                with self._lock:
                    self._latest_jpeg = buf.tobytes()
            self.last_heartbeat = time.time()
            if alerts:
                self._emit_alerts(alerts)
            sleep_for = step_interval - (time.time() - t0)
            if sleep_for > 0:
                time.sleep(sleep_for)
        self._emit_alerts(self.processor.flush_active_falls())

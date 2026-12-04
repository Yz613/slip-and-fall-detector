"""Stream-extract COCO-17 pose keypoints from 4 local ZIP datasets using YOLOv8n-pose on MPS.

Zero disk bloat: extracts one video at a time to a single temp file, runs batched
YOLOv8n-pose (batch=16 on MPS ~73 FPS), immediately deletes the temp video, and saves
compact .pkl keypoint caches under data/extracted_poses/.

Datasets ingested:
  1. CAUCAFall (100 AVI videos: 50 Fall + 50 ADL across 10 subjects)
  2. GMDCSA24 (160 MP4 videos: 79 Fall + 81 ADL across 4 subjects, with CSV fall intervals)
  3. Le2i (130 annotated AVI videos across Coffee_room_01/02 & Home_01/02, exact start/end frames)
  4. University of Essex (10 long MP4 videos -> ~63 exact fall clips + ~110 hard-negative ADL clips)
"""

from __future__ import annotations

import csv
import io
import os
import pickle
import re
import tempfile
import time
import zipfile
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO


DOWNLOADS = os.path.expanduser("~/Downloads")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(PROJECT_ROOT, "data", "extracted_poses")


def get_pose_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _pick_primary_person(res) -> np.ndarray:
    if res.keypoints is None or len(res.keypoints.data) == 0:
        return np.zeros((17, 3), dtype=np.float32)
    kpts_all = res.keypoints.data.cpu().numpy()
    if len(kpts_all) == 1:
        return kpts_all[0].astype(np.float32)
    boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else None
    best_i, best_s = 0, -1.0
    for i in range(len(kpts_all)):
        area = 0.0
        if boxes is not None and i < len(boxes):
            x1, y1, x2, y2 = boxes[i]
            area = max(0.0, float((x2 - x1) * (y2 - y1)))
        sc = area * (0.5 + float(kpts_all[i, :, 2].mean()))
        if sc > best_s:
            best_s = sc
            best_i = i
    return kpts_all[best_i].astype(np.float32)


def extract_video_keypoints(
    pose_model: YOLO,
    video_path: str,
    device: str,
    frame_skip: int = 2,
    batch_size: int = 16,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> Tuple[np.ndarray, float, int]:
    """Extract (T, 17, 3) keypoints from a video file (or sub-segment) using batched YOLOv8n-pose.

    Returns:
        (keypoints_array, effective_fps, raw_frame_count_in_segment)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return np.zeros((0, 17, 3), dtype=np.float32), 15.0, 0

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if raw_fps <= 1.0 or raw_fps > 120.0:
        raw_fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    start_f = int(max(0, round(start_sec * raw_fps))) if start_sec is not None else 0
    end_f = int(round(end_sec * raw_fps)) if end_sec is not None else (total_frames if total_frames > 0 else 10**9)
    if start_f > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    # Adaptive skip: if video is already <=18 FPS, keep every frame; if ~25-30 FPS, skip=2
    eff_skip = 1 if raw_fps <= 18.0 else frame_skip
    eff_fps = raw_fps / float(eff_skip)

    frames_buf: List[np.ndarray] = []
    kpts_out: List[np.ndarray] = []
    cur_f = start_f
    raw_read = 0

    def flush_batch() -> None:
        if not frames_buf:
            return
        results = pose_model.predict(frames_buf, imgsz=640, conf=0.20, device=device, verbose=False)
        for r in results:
            kpts_out.append(_pick_primary_person(r))
        frames_buf.clear()

    while cur_f < end_f:
        ok, fr = cap.read()
        if not ok:
            break
        if (cur_f - start_f) % eff_skip == 0:
            frames_buf.append(fr)
            if len(frames_buf) >= batch_size:
                flush_batch()
        cur_f += 1
        raw_read += 1

    flush_batch()
    cap.release()

    if not kpts_out:
        return np.zeros((0, 17, 3), dtype=np.float32), eff_fps, raw_read
    return np.stack(kpts_out, axis=0).astype(np.float32), eff_fps, raw_read


def _stream_entry_to_temp(zf: zipfile.ZipFile, member: str, suffix: str) -> str:
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    with zf.open(member, "r") as src, open(tmp_path, "wb") as dst:
        while True:
            chunk = src.read(1024 * 1024)
            if not chunk:
                break
            dst.write(chunk)
    return tmp_path


def ingest_caucafall(pose_model: YOLO, device: str) -> None:
    out_path = os.path.join(OUT_DIR, "caucafall.pkl")
    if os.path.exists(out_path):
        print(f"[CAUCAFall] Already extracted: {out_path}")
        return
    zp = os.path.join(DOWNLOADS, "Dataset CAUCAFall.zip")
    t0 = time.time()
    records = []
    with zipfile.ZipFile(zp, "r") as zf:
        vids = sorted(n for n in zf.namelist() if n.lower().endswith(".avi"))
        print(f"[CAUCAFall] Extracting {len(vids)} AVI videos...")
        for idx, v in enumerate(vids, 1):
            parts = v.split("/")
            subj = parts[-3]      # Subject.1 .. Subject.10
            activity = parts[-2]  # Fall backwards, Walk, Sit down, etc.
            label = 1 if activity.lower().startswith("fall") else 0
            tmp = _stream_entry_to_temp(zf, v, ".avi")
            try:
                kpts, eff_fps, _ = extract_video_keypoints(pose_model, tmp, device=device, frame_skip=2)
            finally:
                os.remove(tmp)
            if len(kpts) < 6:
                continue
            records.append({
                "dataset": "CAUCAFall",
                "video_id": f"cauca_{subj}_{os.path.splitext(parts[-1])[0]}",
                "scenario_id": f"cauca_{subj}_{activity.replace(' ', '_')}",
                "subject_id": f"cauca_{subj}",
                "activity": activity,
                "label": label,
                "fps": eff_fps,
                "keypoints": kpts,
                "fall_interval_sec": None,  # short ~4-6s clip centered on action
            })
            if idx % 25 == 0 or idx == len(vids):
                print(f"  [CAUCAFall] {idx}/{len(vids)} done ({time.time()-t0:.1f}s)")
    with open(out_path, "wb") as f:
        pickle.dump(records, f)
    print(f"[CAUCAFall] Saved {len(records)} videos to {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)")


def _parse_gmdcsa_fall_intervals(zf: zipfile.ZipFile) -> Dict[Tuple[str, str], Optional[Tuple[float, float]]]:
    """Parse Fall.csv files for exact [start to end] falling intervals in seconds."""
    intervals: Dict[Tuple[str, str], Optional[Tuple[float, float]]] = {}
    for name in zf.namelist():
        if name.endswith("/Fall.csv"):
            subj = name.split("/")[-2]
            text = zf.read(name).decode("utf-8", errors="replace")
            reader = csv.reader(io.StringIO(text))
            header = next(reader, None)
            for row in reader:
                if not row:
                    continue
                fname = row[0].strip()
                cls_str = row[-1] if len(row) >= 2 else ""
                m = re.search(r"Fall(?:ing)?[^\[]*\[\s*([0-9.]+)\s*to\s*([0-9.]+)\s*\]", cls_str, re.IGNORECASE)
                if m:
                    intervals[(subj, fname)] = (float(m.group(1)), float(m.group(2)))
                else:
                    intervals[(subj, fname)] = None
    return intervals


def ingest_gmdcsa24(pose_model: YOLO, device: str) -> None:
    out_path = os.path.join(OUT_DIR, "gmdcsa24.pkl")
    if os.path.exists(out_path):
        print(f"[GMDCSA24] Already extracted: {out_path}")
        return
    zp = os.path.join(DOWNLOADS, "GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-master.zip")
    t0 = time.time()
    records = []
    with zipfile.ZipFile(zp, "r") as zf:
        fall_map = _parse_gmdcsa_fall_intervals(zf)
        vids = sorted(n for n in zf.namelist() if n.lower().endswith(".mp4"))
        print(f"[GMDCSA24] Extracting {len(vids)} MP4 videos (parsed {len(fall_map)} CSV fall intervals)...")
        for idx, v in enumerate(vids, 1):
            parts = v.split("/")
            subj = parts[-3]   # Subject 1 .. Subject 4
            kind = parts[-2]   # Fall or ADL
            fname = parts[-1]  # 01.mp4
            label = 1 if kind.lower() == "fall" else 0
            tmp = _stream_entry_to_temp(zf, v, ".mp4")
            try:
                kpts, eff_fps, _ = extract_video_keypoints(pose_model, tmp, device=device, frame_skip=2)
            finally:
                os.remove(tmp)
            if len(kpts) < 6:
                continue
            records.append({
                "dataset": "GMDCSA24",
                "video_id": f"gmd_{subj.replace(' ', '')}_{kind}_{os.path.splitext(fname)[0]}",
                "scenario_id": f"gmd_{subj.replace(' ', '')}_{kind}_{os.path.splitext(fname)[0]}",
                "subject_id": f"gmd_{subj.replace(' ', '')}",
                "label": label,
                "fps": eff_fps,
                "keypoints": kpts,
                "fall_interval_sec": fall_map.get((subj, fname)) if label == 1 else None,
            })
            if idx % 30 == 0 or idx == len(vids):
                print(f"  [GMDCSA24] {idx}/{len(vids)} done ({time.time()-t0:.1f}s)")
    with open(out_path, "wb") as f:
        pickle.dump(records, f)
    print(f"[GMDCSA24] Saved {len(records)} videos to {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)")


def ingest_le2i(pose_model: YOLO, device: str) -> None:
    out_path = os.path.join(OUT_DIR, "le2i.pkl")
    if os.path.exists(out_path):
        print(f"[Le2i] Already extracted: {out_path}")
        return
    zp = os.path.join(DOWNLOADS, "archive.zip")
    t0 = time.time()
    records = []
    with zipfile.ZipFile(zp, "r") as zf:
        all_names = set(zf.namelist())
        vids = sorted(n for n in all_names if n.lower().endswith(".avi"))
        # Only use videos with verified ground-truth annotation .txt files (130 vids across Coffee_room_01/02, Home_01/02)
        annotated = []
        for v in vids:
            txt = v.replace("/Videos/", "/Annotation_files/").rsplit(".", 1)[0] + ".txt"
            if txt in all_names:
                annotated.append((v, txt))
        print(f"[Le2i] Extracting {len(annotated)} annotated AVI videos...")
        for idx, (v, txt) in enumerate(annotated, 1):
            lines = zf.read(txt).decode("utf-8", errors="replace").splitlines()
            start_fr = int(lines[0].strip()) if len(lines) >= 1 and lines[0].strip().isdigit() else 0
            end_fr = int(lines[1].strip()) if len(lines) >= 2 and lines[1].strip().isdigit() else 0
            label = 1 if (start_fr > 0 and end_fr > start_fr) else 0
            env = v.split("/")[0]
            vbase = os.path.splitext(os.path.basename(v))[0].replace(" ", "_")

            tmp = _stream_entry_to_temp(zf, v, ".avi")
            try:
                # Read raw fps first so we can map start_fr/end_fr to exact seconds
                cap_tmp = cv2.VideoCapture(tmp)
                raw_fps = float(cap_tmp.get(cv2.CAP_PROP_FPS) or 25.0)
                if raw_fps <= 1.0 or raw_fps > 120.0:
                    raw_fps = 25.0
                cap_tmp.release()
                kpts, eff_fps, _ = extract_video_keypoints(pose_model, tmp, device=device, frame_skip=2)
            finally:
                os.remove(tmp)

            if len(kpts) < 6:
                continue
            fall_iv = (start_fr / raw_fps, end_fr / raw_fps) if label == 1 else None
            records.append({
                "dataset": "Le2i",
                "video_id": f"le2i_{env}_{vbase}",
                "scenario_id": f"le2i_{env}_{vbase}",
                "env": env,
                "label": label,
                "fps": eff_fps,
                "keypoints": kpts,
                "fall_interval_sec": fall_iv,
            })
            if idx % 25 == 0 or idx == len(annotated):
                print(f"  [Le2i] {idx}/{len(annotated)} done ({time.time()-t0:.1f}s)")
    with open(out_path, "wb") as f:
        pickle.dump(records, f)
    print(f"[Le2i] Saved {len(records)} videos to {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)")


def ingest_essex(pose_model: YOLO, device: str) -> None:
    """Extract all 63 labeled fall clips + ~110 diverse hard-negative ADL clips from the 10 Essex videos."""
    out_path = os.path.join(OUT_DIR, "essex.pkl")
    if os.path.exists(out_path):
        print(f"[Essex] Already extracted: {out_path}")
        return
    zp = os.path.join(DOWNLOADS, "posture-monitor-and-fall-detection.zip")
    t0 = time.time()
    records = []
    rng = np.random.default_rng(42)
    with zipfile.ZipFile(zp, "r") as zf:
        vids = sorted(n for n in zf.namelist() if n.lower().endswith(".mp4"))
        print(f"[Essex] Extracting labeled fall & hard-negative posture clips from {len(vids)} long MP4 videos...")
        for v_idx, v in enumerate(vids, 1):
            split_dir, fname = v.split("/")[0], v.split("/")[-1]
            vbase = os.path.splitext(fname)[0]
            csv_name = f"{split_dir}/labels/{vbase}.csv"
            if csv_name not in zf.namelist():
                continue

            rows = list(csv.DictReader(io.StringIO(zf.read(csv_name).decode("utf-8", errors="replace"))))
            fall_rows = []
            neg_rows = []
            for r in rows:
                st = float(r["start_time"])
                en = float(r["end_time"])
                act = r["action"].strip()
                is_f = r["is_fall"].strip().lower() == "true"
                if is_f:
                    fall_rows.append((st, en, act))
                elif act.lower() != "none" and (en - st) >= 1.5:
                    # Prioritize hard-negative posture transitions (Sit, Bend, Squat, Lie, etc.)
                    neg_rows.append((st, en, act))

            # Sample up to 12 diverse non-fall segments per video (favoring non-Stand hard negatives!)
            hard_negs = [x for x in neg_rows if x[2].lower() != "stand"]
            easy_negs = [x for x in neg_rows if x[2].lower() == "stand"]
            rng.shuffle(hard_negs)
            rng.shuffle(easy_negs)
            chosen_negs = hard_negs[:9] + easy_negs[:3]

            tmp = _stream_entry_to_temp(zf, v, ".mp4")
            try:
                for ci, (st, en, act) in enumerate(fall_rows):
                    # Extract [st - 1.5s, en + 1.5s] so we capture pre-fall + fall + floor impact
                    s0 = max(0.0, st - 1.5)
                    e0 = en + 1.5
                    kpts, eff_fps, _ = extract_video_keypoints(
                        pose_model, tmp, device=device, frame_skip=2, start_sec=s0, end_sec=e0
                    )
                    if len(kpts) < 8:
                        continue
                    records.append({
                        "dataset": "Essex",
                        "video_id": f"essex_{vbase}_fall_{ci:02d}",
                        "scenario_id": f"essex_{vbase}",  # group by source video for zero leakage!
                        "activity": act,
                        "label": 1,
                        "fps": eff_fps,
                        "keypoints": kpts,
                        "fall_interval_sec": (max(0.0, st - s0), max(0.5, en - s0)),
                    })
                for ci, (st, en, act) in enumerate(chosen_negs):
                    # Cap non-fall segment to 5.0 seconds for balanced clip length
                    e0 = min(en, st + 5.0)
                    kpts, eff_fps, _ = extract_video_keypoints(
                        pose_model, tmp, device=device, frame_skip=2, start_sec=st, end_sec=e0
                    )
                    if len(kpts) < 8:
                        continue
                    records.append({
                        "dataset": "Essex",
                        "video_id": f"essex_{vbase}_adl_{ci:02d}",
                        "scenario_id": f"essex_{vbase}",
                        "activity": act,
                        "label": 0,
                        "fps": eff_fps,
                        "keypoints": kpts,
                        "fall_interval_sec": None,
                    })
            finally:
                os.remove(tmp)
            print(
                f"  [Essex] {v_idx}/{len(vids)} ({vbase}): +{len(fall_rows)} falls, +{len(chosen_negs)} ADLs ({time.time()-t0:.1f}s)"
            )
    with open(out_path, "wb") as f:
        pickle.dump(records, f)
    print(f"[Essex] Saved {len(records)} clips to {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    device = get_pose_device()
    print(f"Streaming pose extraction using yolov8n-pose.pt on device={device}")
    pose_model = YOLO(os.path.join(PROJECT_ROOT, "pretrained", "yolov8n-pose.pt"))
    t0 = time.time()
    ingest_caucafall(pose_model, device)
    ingest_gmdcsa24(pose_model, device)
    ingest_le2i(pose_model, device)
    ingest_essex(pose_model, device)
    print(f"\nALL 4 NEW DATASETS EXTRACTED IN {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()

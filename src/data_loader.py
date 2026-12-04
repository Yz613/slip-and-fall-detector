"""Dataset loading, sliding-window extraction, and strict scenario-grouped splits.

Guarantees ZERO data leakage:
  - URFD videos are grouped by video_id (fall-01..30, adl-01..40).
  - MCFD multi-camera videos are grouped by scenario_id (chute01..24) so NO two
    cameras recording the same physical fall ever split across train and test.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .features import estimate_reference_scale, extract_sequence_features


@dataclass
class VideoRecord:
    dataset: str          # "URFD", "MCFD", "CAUCAFall", "GMDCSA24", "Le2i", "Essex"
    video_id: str         # unique video identifier
    scenario_id: str      # grouping key for leak-free splits
    label: int            # 1 = fall video, 0 = non-fall ADL video
    keypoints: np.ndarray # (T, 17, 3) raw pixel keypoints [x, y, conf]
    fps: float = 30.0     # effective FPS of keypoints array
    frame_states: np.ndarray | None = None          # optional (T,) URFD states (-1, 0, 1)
    fall_interval_sec: Tuple[float, float] | None = None  # optional exact (start_sec, end_sec) of fall


def load_urfd_frame_labels(data_dir: str) -> Dict[str, Dict[int, int]]:
    """Parse official URFD frame-level labels (-1=upright, 0=falling, 1=lying)."""
    csv_frames: Dict[str, Dict[int, int]] = {}
    for fname in ("urfall-cam0-falls.csv", "urfall-cam0-adls.csv"):
        path = os.path.join(data_dir, fname)
        if not os.path.exists(path):
            continue
        with open(path, "r") as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) >= 3:
                    vid = parts[0].strip()
                    fr = int(parts[1])
                    st = int(parts[2])
                    csv_frames.setdefault(vid, {})[fr] = st
    return csv_frames


def load_datasets(data_dir: str) -> Tuple[List[VideoRecord], List[VideoRecord]]:
    """Load URFD (70 videos) and MCFD (192 videos) with scenario grouping metadata."""
    urfd_csv = load_urfd_frame_labels(data_dir)

    # 1. Load URFD
    urfd_path = os.path.join(data_dir, "hf_pose/poses/URFD_keypoints.pkl")
    with open(urfd_path, "rb") as f:
        urfd_raw = pickle.load(f)

    urfd_records: List[VideoRecord] = []
    for d in urfd_raw:
        kpts = np.asarray(d["keypoints"], dtype=np.float32)
        vid_short = d["video_id"].split("/")[1].replace("-cam0-rgb", "")
        states = None
        if vid_short in urfd_csv:
            T = len(kpts)
            states = np.full(T, -1, dtype=np.int32)
            fr_map = urfd_csv[vid_short]
            for idx in range(T):
                # URFD CSV frames are 1-indexed
                if (idx + 1) in fr_map:
                    states[idx] = fr_map[idx + 1]
        urfd_records.append(
            VideoRecord(
                dataset="URFD",
                video_id=f"urfd_{vid_short}",
                scenario_id=f"urfd_{vid_short}",
                label=int(d["label"]),
                keypoints=kpts,
                frame_states=states,
            )
        )

    # 2. Load MCFD (strictly grouped by chute01..chute24 scenario!)
    mcfd_path = os.path.join(data_dir, "hf_pose/poses/MCFD_keypoints.pkl")
    with open(mcfd_path, "rb") as f:
        mcfd_raw = pickle.load(f)

    mcfd_records: List[VideoRecord] = []
    for d in mcfd_raw:
        kpts = np.asarray(d["keypoints"], dtype=np.float32)
        parts = d["video_id"].split("/")
        chute = parts[1]  # e.g., chute01
        cam = parts[-1]   # e.g., cam1
        mcfd_records.append(
            VideoRecord(
                dataset="MCFD",
                video_id=f"mcfd_{chute}_{cam}",
                scenario_id=f"mcfd_{chute}",
                label=int(d["label"]),
                keypoints=kpts,
                frame_states=None,
            )
        )

    return urfd_records, mcfd_records


def load_all_datasets(data_dir: str) -> List[VideoRecord]:
    """Load URFD + MCFD + all newly extracted datasets (CAUCAFall, GMDCSA24, Le2i, Essex)."""
    urfd, mcfd = load_datasets(data_dir)
    all_recs: List[VideoRecord] = list(urfd) + list(mcfd)

    ext_dir = os.path.join(data_dir, "extracted_poses")
    for fname in ("caucafall.pkl", "gmdcsa24.pkl", "le2i.pkl", "essex.pkl"):
        p = os.path.join(ext_dir, fname)
        if not os.path.exists(p):
            continue
        with open(p, "rb") as f:
            items = pickle.load(f)
        for d in items:
            kpts = np.asarray(d["keypoints"], dtype=np.float32)
            if len(kpts) < 6:
                continue
            all_recs.append(
                VideoRecord(
                    dataset=str(d["dataset"]),
                    video_id=str(d["video_id"]),
                    scenario_id=str(d["scenario_id"]),
                    label=int(d["label"]),
                    keypoints=kpts,
                    fps=float(d.get("fps", 15.0)),
                    frame_states=None,
                    fall_interval_sec=d.get("fall_interval_sec"),
                )
            )
    return all_recs


def fps_scaled_windows(
    rec: VideoRecord,
    win_sec: float = 2.2,
    stride_sec: float = 0.55,
    min_vis_frac: float = 0.45,
) -> List[Tuple[int, int, np.ndarray]]:
    """FPS-invariant sliding windows covering `win_sec` seconds regardless of camera frame rate."""
    fps = max(5.0, float(rec.fps))
    win_len = max(8, int(round(win_sec * fps)))
    # Use slightly wider stride on very long >20s videos to keep runtime brisk
    eff_stride_sec = stride_sec * 1.4 if (len(rec.keypoints) / fps) > 20.0 else stride_sec
    stride = max(2, int(round(eff_stride_sec * fps)))
    return slice_sliding_windows(rec.keypoints, win_len=win_len, stride=stride, min_vis_frac=min_vis_frac)


def build_multidataset_windows(
    records: List[VideoRecord],
    target_len: int = 32,
    max_neg_windows_per_long_video: int = 10,
) -> Tuple[List[np.ndarray], List[int], List[str], List[Tuple[float, float]]]:
    """Build FPS-invariant labeled training windows across all 6 datasets."""
    raw_windows: List[np.ndarray] = []
    labels: List[int] = []
    groups: List[str] = []
    ref_stats: List[Tuple[float, float]] = []

    for rec in records:
        kpts = rec.keypoints
        fps = max(5.0, float(rec.fps))
        s_ref, floor_y, _ = estimate_reference_scale(kpts)
        wins = fps_scaled_windows(rec, win_sec=2.2, stride_sec=0.55, min_vis_frac=0.45)

        if rec.dataset == "URFD":
            w, wy, wg, wr = build_training_windows([rec], win_len=64, stride=16, target_len=target_len)
            raw_windows.extend(w); labels.extend(wy); groups.extend(wg); ref_stats.extend(wr)
            continue

        if rec.label == 0:
            step = max(1, len(wins) // max_neg_windows_per_long_video)
            for _, _, w in wins[::step][:max_neg_windows_per_long_video]:
                raw_windows.append(w)
                labels.append(0)
                groups.append(rec.scenario_id)
                ref_stats.append((s_ref, floor_y))
            continue

        # Positive fall video with exact timestamped fall interval (GMDCSA24, Le2i, Essex)
        if rec.fall_interval_sec is not None:
            fs, fe = rec.fall_interval_sec
            f_dur = max(0.3, fe - fs)
            pos_added = 0
            neg_cands = []
            for s_idx, e_idx, w in wins:
                ws, we = s_idx / fps, e_idx / fps
                ov = max(0.0, min(we, fe) - max(ws, fs))
                if ov >= min(0.55, 0.40 * f_dur):
                    raw_windows.append(w)
                    labels.append(1)
                    groups.append(rec.scenario_id)
                    ref_stats.append((s_ref, floor_y))
                    pos_added += 1
                elif we < (fs - 1.0) or ws > (fe + 2.5):
                    neg_cands.append(w)
            if pos_added == 0 and wins:
                mid = 0.5 * (fs + fe)
                best_w = min(wins, key=lambda x: abs(0.5 * (x[0] + x[1]) / fps - mid))[2]
                raw_windows.append(best_w)
                labels.append(1)
                groups.append(rec.scenario_id)
                ref_stats.append((s_ref, floor_y))
            # Add up to 2 clean far-from-fall walking segments as negatives
            step_n = max(1, len(neg_cands) // 2)
            for w in neg_cands[::step_n][:2]:
                raw_windows.append(w)
                labels.append(0)
                groups.append(rec.scenario_id)
                ref_stats.append((s_ref, floor_y))
        else:
            # Fall video without exact sub-clip timestamps (CAUCAFall, MCFD, GMDCSA24 fallback)
            scored = []
            for idx_w, (s_idx, e_idx, w) in enumerate(wins):
                if window_visibility_frac(w) < 0.55:
                    continue
                _, summ = extract_sequence_features(w, target_len=target_len, s_ref=s_ref, floor_y=floor_y)
                scored.append((_kinematic_fall_proxy_score(summ), idx_w, s_idx, e_idx, w))
            if not scored:
                for idx_w, (s_idx, e_idx, w) in enumerate(wins):
                    _, summ = extract_sequence_features(w, target_len=target_len, s_ref=s_ref, floor_y=floor_y)
                    scored.append((_kinematic_fall_proxy_score(summ), idx_w, s_idx, e_idx, w))
            scored.sort(key=lambda x: x[0], reverse=True)
            top_pos = scored[:2]
            pos_centers = [0.5 * (s + e) / fps for _, _, s, e, _ in top_pos]
            for _, _, _, _, w in top_pos:
                raw_windows.append(w)
                labels.append(1)
                groups.append(rec.scenario_id)
                ref_stats.append((s_ref, floor_y))
            # On longer videos (>10s), also mine up to 2 clearly distant walking negatives
            if (len(kpts) / fps) > 10.0:
                far_negs = []
                for _, _, s, e, w in reversed(scored):
                    c = 0.5 * (s + e) / fps
                    if all(abs(c - pc) > 5.0 for pc in pos_centers):
                        far_negs.append(w)
                    if len(far_negs) >= 2:
                        break
                for w in far_negs:
                    raw_windows.append(w)
                    labels.append(0)
                    groups.append(rec.scenario_id)
                    ref_stats.append((s_ref, floor_y))

    return raw_windows, labels, groups, ref_stats


def window_visibility_frac(kpts: np.ndarray, min_conf: float = 0.15) -> float:
    """Fraction of frames in a window with a visible person (>= 4 confident joints)."""
    if len(kpts) == 0:
        return 0.0
    valid = (kpts[:, :, 2] >= min_conf) & ((kpts[:, :, 0] > 0) | (kpts[:, :, 1] > 0))
    return float((valid.sum(axis=1) >= 4).mean())


def slice_sliding_windows(
    kpts: np.ndarray,
    win_len: int = 64,
    stride: int = 16,
    min_vis_frac: float = 0.45,
) -> List[Tuple[int, int, np.ndarray]]:
    """Slice an arbitrary-length (T, 17, 3) sequence into overlapping visible windows.

    Filters out mostly empty / occluded windows so empty rooms cannot trigger false alarms.
    Returns list of (start_idx, end_idx, window_kpts).
    """
    T = len(kpts)
    if T <= win_len:
        return [(0, T, kpts)]
    all_windows = []
    start = 0
    while start + win_len <= T:
        all_windows.append((start, start + win_len, kpts[start : start + win_len]))
        start += stride
    if all_windows[-1][1] < T:
        all_windows.append((T - win_len, T, kpts[T - win_len : T]))
    vis_windows = [w for w in all_windows if window_visibility_frac(w[2]) >= min_vis_frac]
    return vis_windows if vis_windows else all_windows


def _kinematic_fall_proxy_score(summary: np.ndarray) -> float:
    """Unsupervised kinematic activity-drop proxy used ONLY during training to locate
    the fall-event window inside long unlabeled-timestamp MCFD fall videos (600-5400 frames).

    Uses ONLY physical indices from _build_tabular_summary:
      [-33]=head_drop, [-29]=angle_swing, [-28]=peak_vy, [-12]=frac_horiz_ar, [-10]=frac_low_head, [-3]=impulse.
    """
    head_drop = float(summary[-33])
    angle_swing = float(summary[-29])
    peak_vy = float(summary[-28])
    frac_prone = float(summary[-8])
    short_head_drop = float(summary[-7])
    impulse = float(summary[-3])
    return (
        2.0 * max(0.0, head_drop)
        + 1.5 * max(0.0, short_head_drop)
        + 1.0 * max(0.0, angle_swing)
        + 2.5 * max(0.0, peak_vy)
        + 1.5 * frac_prone
        + 2.0 * max(0.0, impulse)
    )


def build_training_windows(
    records: List[VideoRecord],
    win_len: int = 64,
    stride: int = 16,
    target_len: int = 32,
    max_neg_windows_per_long_video: int = 10,
) -> Tuple[List[np.ndarray], List[int], List[str], List[Tuple[float, float]]]:
    """Extract labeled raw keypoint windows + track-level (s_ref, floor_y) for training.

    For URFD fall videos: uses exact official frame-level annotations (state == 0 transition).
    For URFD ADL videos: all sliding windows are negative (includes hard negatives!).
    For MCFD non-fall videos: evenly sampled negative windows across the sequence.
    For MCFD fall videos: top-3 peak-drop windows as positives + distant low-activity windows as negatives.
    """
    raw_windows: List[np.ndarray] = []
    labels: List[int] = []
    groups: List[str] = []
    ref_stats: List[Tuple[float, float]] = []

    for rec in records:
        kpts = rec.keypoints
        s_ref, floor_y, _ = estimate_reference_scale(kpts)
        wins = slice_sliding_windows(kpts, win_len=win_len, stride=stride)

        if rec.dataset == "URFD":
            if rec.label == 0:
                # All ADL windows are non-fall (including hard-negative crouching/sitting/lying!)
                for _, _, w in wins:
                    raw_windows.append(w)
                    labels.append(0)
                    groups.append(rec.scenario_id)
                    ref_stats.append((s_ref, floor_y))
            else:
                # Fall video with exact frame-level ground truth
                st = rec.frame_states
                pos_added = 0
                for s_idx, e_idx, w in wins:
                    if st is not None:
                        w_st = st[s_idx:e_idx]
                        n_trans = int((w_st == 0).sum())
                        n_lying = int((w_st == 1).sum())
                        if n_trans >= 8 or (n_trans >= 3 and n_lying >= 5):
                            raw_windows.append(w)
                            labels.append(1)
                            groups.append(rec.scenario_id)
                            ref_stats.append((s_ref, floor_y))
                            pos_added += 1
                        elif n_trans == 0 and n_lying == 0:
                            # Purely pre-fall upright walking segment -> clean negative!
                            raw_windows.append(w)
                            labels.append(0)
                            groups.append(rec.scenario_id)
                            ref_stats.append((s_ref, floor_y))
                # Safety fallback if a short clip had fewer transition frames
                if pos_added == 0:
                    raw_windows.append(kpts)
                    labels.append(1)
                    groups.append(rec.scenario_id)
                    ref_stats.append((s_ref, floor_y))
        else:
            # MCFD long multi-camera videos
            if rec.label == 0:
                step = max(1, len(wins) // max_neg_windows_per_long_video)
                for _, _, w in wins[::step][:max_neg_windows_per_long_video]:
                    raw_windows.append(w)
                    labels.append(0)
                    groups.append(rec.scenario_id)
                    ref_stats.append((s_ref, floor_y))
            else:
                # Score all visible sliding windows with unsupervised kinematic proxy to locate fall event
                scored = []
                for idx_w, (s_idx, e_idx, w) in enumerate(wins):
                    if window_visibility_frac(w) < 0.65:
                        continue
                    _, summ = extract_sequence_features(w, target_len=target_len, s_ref=s_ref, floor_y=floor_y)
                    scored.append((_kinematic_fall_proxy_score(summ), idx_w, s_idx, e_idx, w))
                if not scored:
                    for idx_w, (s_idx, e_idx, w) in enumerate(wins):
                        _, summ = extract_sequence_features(w, target_len=target_len, s_ref=s_ref, floor_y=floor_y)
                        scored.append((_kinematic_fall_proxy_score(summ), idx_w, s_idx, e_idx, w))
                scored.sort(key=lambda x: x[0], reverse=True)
                # Take top-2 highest kinematic drop windows as fall positives
                top_pos = scored[:2]
                pos_centers = [(s + e) / 2.0 for _, _, s, e, _ in top_pos]
                for _, _, _, _, w in top_pos:
                    raw_windows.append(w)
                    labels.append(1)
                    groups.append(rec.scenario_id)
                    ref_stats.append((s_ref, floor_y))
                # Take up to 2 clearly distant (far from fall event) walking windows as negatives
                far_negs = []
                for sc, _, s, e, w in reversed(scored):
                    c = (s + e) / 2.0
                    if all(abs(c - pc) > 180 for pc in pos_centers):
                        far_negs.append(w)
                    if len(far_negs) >= 2:
                        break
                for w in far_negs:
                    raw_windows.append(w)
                    labels.append(0)
                    groups.append(rec.scenario_id)
                    ref_stats.append((s_ref, floor_y))

    return raw_windows, labels, groups, ref_stats

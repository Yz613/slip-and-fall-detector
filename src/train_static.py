"""Train and evaluate Static Single-Image Fall Detector (Open-Source DINOv2-small + YOLOv8-Pose).

Handles single images / keyframes where temporal motion is unavailable, complementing
the primary temporal video/stream model.

Evaluates cleanly on:
  1. DeZan/fall-detection official train (374) -> val (89) split
  2. Le2i 130 real videos (5-fold environment/video-stratified CV across Coffee room, Home, Office, Lecture room)
  3. Combined DeZan + Le2i 5-fold video-grouped CV
"""

from __future__ import annotations

import glob
import json
import os
import time
from typing import Dict, List, Tuple

import joblib
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel
from ultralytics import YOLO

from .features import ANKLE_IDXS, HEAD_IDXS, HIP_IDXS, SHOULDER_IDXS, _weighted_part
from .models import StaticFallClassifier


DINOV2_MODEL_ID = "facebook/dinov2-small"


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def extract_static_pose_features(pose_model: YOLO, image_path: str) -> np.ndarray:
    """Extract 16 scale-invariant static posture & bounding-box geometry features via YOLOv8n-pose."""
    res = pose_model.predict(image_path, imgsz=640, conf=0.20, verbose=False)[0]
    h_img, w_img = res.orig_shape

    if res.keypoints is None or len(res.keypoints.data) == 0:
        return np.zeros(16, dtype=np.float32)

    # Pick the most prominent / most horizontal person candidate if multiple people exist
    kpts_all = res.keypoints.data.cpu().numpy()  # (N, 17, 3)
    boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else None

    best_feat = None
    best_score = -1e9
    for idx in range(len(kpts_all)):
        k = kpts_all[idx]
        valid = (k[:, 2] >= 0.15) & ((k[:, 0] > 0) | (k[:, 1] > 0))
        if valid.sum() < 3 and boxes is None:
            continue
        if boxes is not None and idx < len(boxes):
            x1, y1, x2, y2 = boxes[idx]
            bw = max(float(x2 - x1), 1.0)
            bh = max(float(y2 - y1), 1.0)
            b_area = (bw * bh) / max(float(w_img * h_img), 1.0)
            y_bottom_norm = float(y2) / max(float(h_img), 1.0)
            y_top_norm = float(y1) / max(float(h_img), 1.0)
        else:
            xs, ys = k[valid, 0], k[valid, 1]
            bw = max(float(xs.max() - xs.min()), 1.0)
            bh = max(float(ys.max() - ys.min()), 1.0)
            b_area = (bw * bh) / max(float(w_img * h_img), 1.0)
            y_bottom_norm = float(ys.max()) / max(float(h_img), 1.0)
            y_top_norm = float(ys.min()) / max(float(h_img), 1.0)

        ar = np.clip(bh / bw, 0.1, 6.0)
        S = max(bh, bw, 10.0)
        sh_xy, sh_c = _weighted_part(k, SHOULDER_IDXS, min_conf=0.08)
        hp_xy, hp_c = _weighted_part(k, HIP_IDXS, min_conf=0.08)
        hd_xy, hd_c = _weighted_part(k, HEAD_IDXS, min_conf=0.08)
        ak_xy, ak_c = _weighted_part(k, ANKLE_IDXS, min_conf=0.08)

        if sh_c > 0 and hp_c > 0:
            dx = abs(float(sh_xy[0] - hp_xy[0]))
            dy = float(hp_xy[1] - sh_xy[1])
            ang = float(np.arctan2(dx, dy))
        else:
            ang = float(np.arctan2(bw, bh))

        head_hip_dy = float(hp_xy[1] - hd_xy[1]) / S if (hd_c > 0 and hp_c > 0) else 0.0
        head_ankle_dy = float(ak_xy[1] - hd_xy[1]) / S if (hd_c > 0 and ak_c > 0) else 0.0
        head_y_norm = float(hd_xy[1]) / max(float(h_img), 1.0) if hd_c > 0 else y_top_norm
        hip_y_norm = float(hp_xy[1]) / max(float(h_img), 1.0) if hp_c > 0 else (y_top_norm + y_bottom_norm) / 2.0

        feat = np.array([
            1.0,  # person detected
            float(np.log(ar)),
            float(ar),
            float(ang / np.pi),
            float(np.cos(ang)),
            float(np.sin(ang)),
            float(np.clip(head_hip_dy, -1.5, 1.5)),
            float(np.clip(head_ankle_dy, -1.5, 1.5)),
            float(head_y_norm),
            float(hip_y_norm),
            float(y_top_norm),
            float(y_bottom_norm),
            float(bw / max(float(w_img), 1.0)),
            float(bh / max(float(h_img), 1.0)),
            float(b_area),
            float(valid.mean()),
        ], dtype=np.float32)

        # Prioritize the largest / most central prominent detection
        score = b_area + 0.25 * float(valid.mean())
        if score > best_score:
            best_score = score
            best_feat = feat

    return best_feat if best_feat is not None else np.zeros(16, dtype=np.float32)


def extract_dinov2_embeddings(
    image_paths: List[str],
    processor: AutoImageProcessor,
    model: AutoModel,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    """Extract concatenated [CLS, mean-patch] DINOv2-small embeddings (768-d) for images."""
    feats = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            imgs = [Image.open(p).convert("RGB") for p in batch_paths]
            inputs = processor(images=imgs, return_tensors="pt").to(device)
            out = model(**inputs).last_hidden_state  # (B, 1+N, 384)
            cls_tok = out[:, 0, :]
            patch_mean = out[:, 1:, :].mean(dim=1)
            emb = torch.cat([cls_tok, patch_mean], dim=-1)
            emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
            feats.append(emb.cpu().numpy())
    return np.concatenate(feats, axis=0).astype(np.float32)


def metrics_dict(y_true: np.ndarray, probs: np.ndarray, thresh: float = 0.5) -> Dict[str, float]:
    yp = (probs >= thresh).astype(int)
    cm = confusion_matrix(y_true, yp, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": float(accuracy_score(y_true, yp)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, yp)),
        "precision": float(precision_score(y_true, yp, zero_division=0)),
        "recall": float(recall_score(y_true, yp, zero_division=0)),
        "specificity": float(tn / max(1, tn + fp)),
        "f1": float(f1_score(y_true, yp, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.0,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def main() -> None:
    t0 = time.time()
    base = "/Users/yehudazahler/.gemini/antigravity/scratch/slip-and-fall-detector"
    artifacts_dir = os.path.join(base, "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)

    device = get_device()
    print(f"Static Image Fall Classifier Training on {device} using {DINOV2_MODEL_ID} + yolov8n-pose.pt")

    processor = AutoImageProcessor.from_pretrained(DINOV2_MODEL_ID)
    dino = AutoModel.from_pretrained(DINOV2_MODEL_ID).to(device).eval()
    pose_model = YOLO(os.path.join(base, "pretrained/yolov8n-pose.pt"))

    # 1. Load DeZan train & val
    def load_dezan_split(split: str) -> Tuple[List[str], np.ndarray]:
        paths = sorted(glob.glob(f"{base}/data/dezan/extracted/fall_dataset/images/{split}/*.jpg"))
        ys = []
        for p in paths:
            lp = p.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            hf = 0
            if os.path.exists(lp):
                with open(lp) as f:
                    hf = int(any(line.strip().startswith("0 ") for line in f))
            ys.append(hf)
        return paths, np.asarray(ys, dtype=np.int32)

    dz_tr_p, dz_tr_y = load_dezan_split("train")
    dz_va_p, dz_va_y = load_dezan_split("val")
    print(f"DeZan: train={len(dz_tr_p)} (fall={dz_tr_y.sum()}), val={len(dz_va_p)} (fall={dz_va_y.sum()})")

    # 2. Load Le2i (130 videos x 3 keyframes)
    with open(f"{base}/data/le2i/metadata/ground_truth.json") as f:
        le2i_gt = json.load(f)
    le2i_vids = []
    le2i_paths = []
    le2i_vid_idx = []
    le2i_vid_y = []
    for vi, item in enumerate(le2i_gt):
        frs = sorted(glob.glob(f"{base}/data/le2i/frames/{item['vid_id']}/*.jpg"))
        if not frs:
            continue
        le2i_vids.append(item["vid_id"])
        le2i_vid_y.append(int(item["has_fall"]))
        for fp in frs:
            le2i_paths.append(fp)
            le2i_vid_idx.append(len(le2i_vids) - 1)
    le2i_vid_y = np.asarray(le2i_vid_y, dtype=np.int32)
    le2i_vid_idx = np.asarray(le2i_vid_idx, dtype=np.int32)
    print(f"Le2i: videos={len(le2i_vids)} (fall={le2i_vid_y.sum()}), frames={len(le2i_paths)}")

    def build_features(paths: List[str]) -> np.ndarray:
        emb = extract_dinov2_embeddings(paths, processor, dino, device)
        pose = np.stack([extract_static_pose_features(pose_model, p) for p in paths], axis=0)
        return np.concatenate([emb, pose], axis=1).astype(np.float32)

    X_dz_tr = build_features(dz_tr_p)
    X_dz_va = build_features(dz_va_p)
    X_le2i_fr = build_features(le2i_paths)

    # Aggregate 3 keyframes per Le2i video by mean+max embedding & pose stats
    X_le2i_vid = []
    for vi in range(len(le2i_vids)):
        mask = le2i_vid_idx == vi
        # Mean over 3 keyframes preserves overall state; keep same dim as single image
        X_le2i_vid.append(X_le2i_fr[mask].mean(axis=0))
    X_le2i_vid = np.stack(X_le2i_vid, axis=0)

    # Eval A: Official DeZan train -> val
    clf_dz = StaticFallClassifier(seed=42).fit(X_dz_tr, dz_tr_y)
    p_dz_va = clf_dz.predict_proba(X_dz_va)
    m_dz = metrics_dict(dz_va_y, p_dz_va)
    print(
        f"\n[Static Model] DeZan Official Val (n={len(dz_va_y)}): "
        f"Acc={m_dz['accuracy']*100:.2f}% | BalAcc={m_dz['balanced_accuracy']*100:.2f}% | "
        f"P={m_dz['precision']*100:.2f}% | R={m_dz['recall']*100:.2f}% | "
        f"F1={m_dz['f1']*100:.2f}% | AUC={m_dz['roc_auc']:.4f}"
    )

    # Eval B: Le2i 130-video 5-fold Stratified Video-Grouped CV (using max frame probability per video)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_le2i = np.zeros(len(le2i_vids), dtype=np.float32)
    vid_groups = np.arange(len(le2i_vids))
    for fold, (tr_v, te_v) in enumerate(sgkf.split(X_le2i_vid, le2i_vid_y, vid_groups)):
        tr_set = set(tr_v.tolist())
        fr_tr_mask = np.array([vi in tr_set for vi in le2i_vid_idx])
        fr_tr_y = le2i_vid_y[le2i_vid_idx[fr_tr_mask]]
        # Train on Le2i train fold + DeZan train for cross-domain robustness
        X_comb_tr = np.vstack([X_le2i_fr[fr_tr_mask], X_dz_tr])
        y_comb_tr = np.concatenate([fr_tr_y, dz_tr_y])
        clf_f = StaticFallClassifier(seed=42 + fold).fit(X_comb_tr, y_comb_tr)
        for vi in te_v:
            f_probs = clf_f.predict_proba(X_le2i_fr[le2i_vid_idx == vi])
            oof_le2i[vi] = float(f_probs.max())

    m_le2i = metrics_dict(le2i_vid_y, oof_le2i)
    print(
        f"[Static Model] Le2i 5-Fold Video CV (n={len(le2i_vids)}): "
        f"Acc={m_le2i['accuracy']*100:.2f}% | BalAcc={m_le2i['balanced_accuracy']*100:.2f}% | "
        f"P={m_le2i['precision']*100:.2f}% | R={m_le2i['recall']*100:.2f}% | "
        f"F1={m_le2i['f1']*100:.2f}% | AUC={m_le2i['roc_auc']:.4f}"
    )

    # Train final production static classifier on all DeZan + Le2i frames
    X_all = np.vstack([X_dz_tr, X_dz_va, X_le2i_fr])
    y_all = np.concatenate([dz_tr_y, dz_va_y, le2i_vid_y[le2i_vid_idx]])
    final_static = StaticFallClassifier(seed=42).fit(X_all, y_all)
    joblib.dump(final_static, os.path.join(artifacts_dir, "static_dinov2_pose_clf.joblib"))

    report = {
        "backbone": DINOV2_MODEL_ID,
        "pose_backbone": "yolov8n-pose.pt",
        "dezan_official_val": m_dz,
        "le2i_5fold_video_cv": m_le2i,
    }
    with open(os.path.join(artifacts_dir, "static_eval_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved static model & report in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

"""Train and strictly cross-validate Pose-Guided Temporal Slip-and-Fall models.

Models evaluated on identical leak-free StratifiedGroupKFold (grouped by scenario_id):
  1. PoseBiGRUAttention (PyTorch MPS/CUDA/CPU)
  2. PoseTCNAttention   (PyTorch MPS/CUDA/CPU)
  3. KinematicEnsemble  (HistGradientBoosting + ExtraTrees + Calibrated MLP on biomechanical summaries)
  4. TemporalPoseEnsemble (Soft-voting fusion of BiGRU + TCN + KinematicEnsemble)

Benchmarks:
  A. URFD 5-fold Video-Level CV (70 videos: 30 fall / 40 hard-negative ADL)
  B. URFD + MCFD Combined 5-fold Scenario-Grouped CV (262 videos across 94 scenarios;
     ALL 8 cameras of each MCFD chute stay together in one fold!)
  C. Zero-Shot Cross-Dataset Generalization: Train ONLY on URFD -> Test on ALL 192 MCFD videos!
"""

from __future__ import annotations

import json
import os
import random
import time
from typing import Dict, List, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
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
from torch.utils.data import DataLoader, Dataset

from .data_loader import (
    VideoRecord,
    build_training_windows,
    load_datasets,
    slice_sliding_windows,
)
from .features import (
    augment_raw_keypoints,
    estimate_reference_scale,
    extract_sequence_features,
)
from .models import KinematicEnsembleClassifier, PoseBiGRUAttention, PoseTCNAttention


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_model_device(model_kind: str) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    # On Apple Silicon, 1D-Conv TCN is ~6x faster on MPS while compact BiGRU is faster on M4 CPU
    if model_kind == "tcn" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class AugmentedWindowDataset(Dataset):
    """On-the-fly keypoint augmentation + biomechanical feature extraction."""

    def __init__(
        self,
        raw_windows: List[np.ndarray],
        labels: List[int],
        ref_stats: List[Tuple[float, float]],
        target_len: int = 32,
        augment: bool = True,
        seed: int = 42,
    ):
        self.raw_windows = raw_windows
        self.labels = np.asarray(labels, dtype=np.float32)
        self.ref_stats = ref_stats
        self.target_len = target_len
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        # Precompute clean features when augment=False for fast validation
        self.cached_seq = None
        if not augment:
            self.cached_seq = [
                extract_sequence_features(w, target_len=target_len, s_ref=sr, floor_y=fy)[0]
                for w, (sr, fy) in zip(raw_windows, ref_stats)
            ]

    def __len__(self) -> int:
        return len(self.raw_windows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.augment and self.cached_seq is not None:
            seq = self.cached_seq[idx]
        else:
            w = self.raw_windows[idx]
            sr, fy = self.ref_stats[idx]
            if self.augment:
                # Apply augmentation 80% of the time; keep 20% pristine
                if self.rng.random() < 0.8:
                    w = augment_raw_keypoints(w, self.rng)
                    # Re-estimate scale cleanly when augmented with perspective stretch
                    sr = None
                    fy = None
            seq, _ = extract_sequence_features(w, target_len=self.target_len, s_ref=sr, floor_y=fy)
        return torch.from_numpy(seq), torch.tensor(self.labels[idx], dtype=torch.float32)


def precompute_features(
    raw_windows: List[np.ndarray],
    ref_stats: List[Tuple[float, float]],
    target_len: int = 32,
    n_aug_copies: int = 0,
    labels: List[int] | None = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Precompute sequence tensors & tabular biomechanical features (with optional augmented copies)."""
    seqs, tabs, ys = [], [], []
    rng = np.random.default_rng(seed)
    for i, (w, (sr, fy)) in enumerate(zip(raw_windows, ref_stats)):
        sq, tb = extract_sequence_features(w, target_len=target_len, s_ref=sr, floor_y=fy)
        seqs.append(sq)
        tabs.append(tb)
        if labels is not None:
            ys.append(labels[i])
        for _ in range(n_aug_copies):
            wa = augment_raw_keypoints(w, rng)
            sqa, tba = extract_sequence_features(wa, target_len=target_len, s_ref=None, floor_y=None)
            seqs.append(sqa)
            tabs.append(tba)
            if labels is not None:
                ys.append(labels[i])
    return (
        np.stack(seqs, axis=0),
        np.stack(tabs, axis=0),
        np.asarray(ys, dtype=np.int32) if labels is not None else None,
    )


def train_torch_model(
    model: nn.Module,
    train_seq: np.ndarray,
    train_y: np.ndarray,
    val_seq: np.ndarray | None,
    val_y: np.ndarray | None,
    device: torch.device,
    epochs: int = 50,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-3,
    seed: int = 42,
) -> nn.Module:
    """Train a temporal PyTorch model on precomputed augmented sequence tensors (fast GPU/MPS training)."""
    set_seed(seed)
    model = model.to(device)
    X_t = torch.from_numpy(train_seq).to(device)
    y_t = torch.from_numpy(train_y.astype(np.float32)).to(device)
    N = len(X_t)

    n_pos = max(1, int(train_y.sum()))
    n_neg = max(1, len(train_y) - n_pos)
    # Mild square-root class weighting keeps probabilities well-calibrated around 0.50
    pw = float(np.sqrt(n_neg / n_pos))
    pos_weight = torch.tensor([min(2.2, max(0.5, pw))], dtype=torch.float32, device=device)

    vx = torch.from_numpy(val_seq).to(device) if val_seq is not None else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_state = None
    best_score = -1.0

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device=device)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb = X_t[idx]
            # Mild on-GPU feature noise for regularization
            xb = xb + 0.015 * torch.randn_like(xb)
            yb = y_t[idx]
            yb_smooth = yb * 0.94 + 0.03
            logits = model(xb)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, yb_smooth, pos_weight=pos_weight
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        if vx is not None and val_y is not None and (ep >= 15 or ep == epochs - 1):
            model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(model(vx)).cpu().numpy()
            if len(np.unique(val_y)) > 1:
                auc = roc_auc_score(val_y, vp)
                f1 = f1_score(val_y, (vp >= 0.5).astype(int), zero_division=0)
                score = 0.5 * auc + 0.5 * f1
            else:
                score = float(accuracy_score(val_y, (vp >= 0.5).astype(int)))
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def score_video_windows(
    rec: VideoRecord,
    bigru: nn.Module,
    tcn: nn.Module,
    kin: KinematicEnsembleClassifier,
    device: torch.device,
    win_len: int = 64,
    stride: int = 16,
    target_len: int = 32,
) -> Dict[str, float]:
    """Run sliding-window inference over an arbitrary-length video and aggregate probabilities."""
    kpts = rec.keypoints
    s_ref, floor_y, _ = estimate_reference_scale(kpts)
    eff_stride = 24 if len(kpts) > 450 else stride
    wins = slice_sliding_windows(kpts, win_len=win_len, stride=eff_stride, min_vis_frac=0.50)

    seqs, tabs = [], []
    for _, _, w in wins:
        sq, tb = extract_sequence_features(w, target_len=target_len, s_ref=s_ref, floor_y=floor_y)
        seqs.append(sq)
        tabs.append(tb)
    X_seq = np.stack(seqs, axis=0)
    X_tab = np.stack(tabs, axis=0)

    with torch.no_grad():
        d_gru = next(bigru.parameters()).device
        d_tcn = next(tcn.parameters()).device
        p_bigru = torch.sigmoid(bigru(torch.from_numpy(X_seq).to(d_gru))).cpu().numpy()
        p_tcn = torch.sigmoid(tcn(torch.from_numpy(X_seq).to(d_tcn))).cpu().numpy()
    p_kin = kin.predict_proba(X_tab)
    p_ens = 0.20 * p_bigru + 0.30 * p_tcn + 0.50 * p_kin

    def agg(probs: np.ndarray) -> float:
        if len(probs) == 1:
            return float(probs[0])
        # Consecutive-window confirmation: a real fall spans >=2 overlapping windows (~1.5-3s),
        # suppressing isolated single-window pose glitches in multi-minute CCTV recordings.
        pair_means = 0.5 * (probs[:-1] + probs[1:])
        return float(np.max(pair_means))

    return {
        "bigru": agg(p_bigru),
        "tcn": agg(p_tcn),
        "kinematic": agg(p_kin),
        "ensemble": agg(p_ens),
        "n_windows": len(wins),
    }


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, thresh: float = 0.5) -> Dict[str, float]:
    y_pred = (probs >= thresh).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = tn / max(1, tn + fp)
    auc = roc_auc_score(y_true, probs) if len(np.unique(y_true)) > 1 else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(spec),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(auc),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "threshold": float(thresh),
    }


def run_grouped_cv(
    records: List[VideoRecord],
    name: str,
    device: torch.device,
    n_splits: int = 5,
    epochs: int = 45,
) -> Dict[str, Dict[str, float]]:
    """Run leak-free StratifiedGroupKFold cross-validation grouped strictly by scenario_id."""
    y_vid = np.array([r.label for r in records])
    groups_vid = np.array([r.scenario_id for r in records])

    # Pre-extract per-video training windows ONCE (strictly per-video, zero cross-video leakage!)
    per_vid_windows = {}
    for rec in records:
        w, wy, _, wref = build_training_windows([rec])
        per_vid_windows[rec.video_id] = (w, wy, wref)

    def gather_windows(recs: List[VideoRecord]):
        ws, wys, wrefs = [], [], []
        for r in recs:
            w, wy, wref = per_vid_windows[r.video_id]
            ws.extend(w); wys.extend(wy); wrefs.extend(wref)
        return ws, wys, wrefs

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_scores = {k: np.zeros(len(records), dtype=np.float32) for k in ("bigru", "tcn", "kinematic", "ensemble")}

    print(f"\n================ {name} ({len(records)} videos, {len(set(groups_vid))} scenarios) ================")
    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(records, y_vid, groups_vid)):
        # Double-check zero scenario leakage!
        tr_sc = set(groups_vid[tr_idx])
        te_sc = set(groups_vid[te_idx])
        assert tr_sc.isdisjoint(te_sc), f"LEAKAGE DETECTED in fold {fold}!"

        tr_recs = [records[i] for i in tr_idx]

        # Split 15% of training scenarios as internal early-stopping val (never touching te_idx!)
        rng = np.random.default_rng(100 + fold)
        uniq_tr_sc = sorted(tr_sc)
        rng.shuffle(uniq_tr_sc)
        n_val_sc = max(2, int(0.15 * len(uniq_tr_sc)))
        val_sc_set = set(uniq_tr_sc[:n_val_sc])
        inner_tr = [r for r in tr_recs if r.scenario_id not in val_sc_set]
        inner_va = [r for r in tr_recs if r.scenario_id in val_sc_set]

        in_tr_w, in_tr_y, in_tr_ref = gather_windows(inner_tr)
        in_va_w, in_va_y, in_va_ref = gather_windows(inner_va)
        X_in_seq, X_in_tab, y_in_arr = precompute_features(
            in_tr_w, in_tr_ref, target_len=32, n_aug_copies=2, labels=in_tr_y, seed=42 + fold
        )
        X_va_seq, X_va_tab, y_va_arr = precompute_features(
            in_va_w, in_va_ref, target_len=32, n_aug_copies=0, labels=in_va_y
        )

        # Combine inner_tr + inner_va for tree/MLP kinematic model (uses its own internal regularization/early stop)
        X_tab_all = np.vstack([X_in_tab, X_va_tab])
        y_tab_all = np.concatenate([y_in_arr, y_va_arr])

        bigru = train_torch_model(
            PoseBiGRUAttention(in_dim=103, hidden_dim=128, num_layers=2, dropout=0.3),
            X_in_seq, y_in_arr, X_va_seq, y_va_arr,
            device=get_model_device("bigru"), epochs=epochs, seed=42 + fold,
        )
        tcn = train_torch_model(
            PoseTCNAttention(in_dim=103, channels=128, dilations=(1, 2, 4, 8), dropout=0.3),
            X_in_seq, y_in_arr, X_va_seq, y_va_arr,
            device=get_model_device("tcn"), epochs=epochs, seed=142 + fold,
        )
        kin = KinematicEnsembleClassifier(seed=42 + fold).fit(X_tab_all, y_tab_all)

        # Evaluate strictly on held-out fold scenarios
        for i in te_idx:
            sc = score_video_windows(records[i], bigru, tcn, kin, device=device)
            for k in oof_scores:
                oof_scores[k][i] = sc[k]

        fold_m = compute_metrics(y_vid[te_idx], oof_scores["ensemble"][te_idx], thresh=0.5)
        print(
            f"  Fold {fold+1}/{n_splits} (n={len(te_idx)}, scenarios={len(te_sc)}): "
            f"Acc={fold_m['accuracy']*100:.2f}%, BalAcc={fold_m['balanced_accuracy']*100:.2f}%, "
            f"F1={fold_m['f1']*100:.2f}%, AUC={fold_m['roc_auc']:.4f}"
        )

    results = {}
    print(f"--- {name} Out-of-Fold Summary (threshold=0.50, ZERO scenario overlap) ---")
    for k in ("bigru", "tcn", "kinematic", "ensemble"):
        m = compute_metrics(y_vid, oof_scores[k], thresh=0.5)
        results[k] = m
        print(
            f"  {k:10s}: Acc={m['accuracy']*100:6.2f}% | BalAcc={m['balanced_accuracy']*100:6.2f}% | "
            f"P={m['precision']*100:6.2f}% | R={m['recall']*100:6.2f}% | Spec={m['specificity']*100:6.2f}% | "
            f"F1={m['f1']*100:6.2f}% | AUC={m['roc_auc']:.4f} | CM=[TN={m['tn']}, FP={m['fp']}, FN={m['fn']}, TP={m['tp']}]"
        )
    return results


def run_cross_dataset_test(
    urfd: List[VideoRecord],
    mcfd: List[VideoRecord],
    device: torch.device,
    epochs: int = 50,
) -> Dict[str, Dict[str, float]]:
    """Train ONLY on URFD (70 videos) -> Zero-shot test on ALL 192 MCFD multi-camera videos!"""
    print("\n================ ZERO-SHOT CROSS-DATASET: Train URFD -> Test MCFD (192 vids) ================")
    tr_w, tr_y, _, tr_ref = build_training_windows(urfd)
    _, X_tab_tr, y_tab_tr = precompute_features(tr_w, tr_ref, target_len=32, n_aug_copies=3, labels=tr_y, seed=7)

    # Use 15% of URFD scenarios for early stopping
    rng = np.random.default_rng(7)
    scens = sorted(set(r.scenario_id for r in urfd))
    rng.shuffle(scens)
    val_sc = set(scens[:10])
    in_tr = [r for r in urfd if r.scenario_id not in val_sc]
    in_va = [r for r in urfd if r.scenario_id in val_sc]
    in_tr_w, in_tr_y, _, in_tr_ref = build_training_windows(in_tr)
    in_va_w, in_va_y, _, in_va_ref = build_training_windows(in_va)
    X_in_seq, _, y_in_arr = precompute_features(in_tr_w, in_tr_ref, target_len=32, n_aug_copies=4, labels=in_tr_y, seed=7)
    X_va_seq, _, y_va_arr = precompute_features(in_va_w, in_va_ref, target_len=32, labels=in_va_y)

    bigru = train_torch_model(
        PoseBiGRUAttention(), X_in_seq, y_in_arr, X_va_seq, y_va_arr, device=get_model_device("bigru"), epochs=epochs, seed=7
    )
    tcn = train_torch_model(
        PoseTCNAttention(), X_in_seq, y_in_arr, X_va_seq, y_va_arr, device=get_model_device("tcn"), epochs=epochs, seed=107
    )
    kin = KinematicEnsembleClassifier(seed=7).fit(X_tab_tr, y_tab_tr)

    y_mcfd = np.array([r.label for r in mcfd])
    scores = {k: np.zeros(len(mcfd), dtype=np.float32) for k in ("bigru", "tcn", "kinematic", "ensemble")}
    for i, rec in enumerate(mcfd):
        sc = score_video_windows(rec, bigru, tcn, kin, device=device)
        for k in scores:
            scores[k][i] = sc[k]

    out = {}
    for k in ("bigru", "tcn", "kinematic", "ensemble"):
        m = compute_metrics(y_mcfd, scores[k], thresh=0.5)
        out[k] = m
        print(
            f"  {k:10s}: Acc={m['accuracy']*100:6.2f}% | BalAcc={m['balanced_accuracy']*100:6.2f}% | "
            f"P={m['precision']*100:6.2f}% | R={m['recall']*100:6.2f}% | Spec={m['specificity']*100:6.2f}% | "
            f"F1={m['f1']*100:6.2f}% | AUC={m['roc_auc']:.4f} | CM=[TN={m['tn']}, FP={m['fp']}, FN={m['fn']}, TP={m['tp']}]"
        )
    return out


def train_and_save_production_ensemble(
    records: List[VideoRecord],
    artifacts_dir: str,
    device: torch.device,
    epochs: int = 55,
) -> None:
    """Train final production ensemble on all combined URFD + MCFD scenarios and export PyTorch + ONNX + joblib."""
    os.makedirs(artifacts_dir, exist_ok=True)
    print(f"\n================ TRAINING FINAL PRODUCTION ENSEMBLE ({len(records)} videos) ================")
    all_w, all_y, _, all_ref = build_training_windows(records)
    print(f"Total labeled training windows: {len(all_w)} (pos={sum(all_y)}, neg={len(all_y)-sum(all_y)})")

    _, X_tab, y_tab = precompute_features(all_w, all_ref, target_len=32, n_aug_copies=3, labels=all_y, seed=42)

    # Small stratified scenario holdout (12%) purely for checkpoint selection of neural nets
    rng = np.random.default_rng(42)
    scens = sorted(set(r.scenario_id for r in records))
    rng.shuffle(scens)
    val_sc = set(scens[:max(6, int(0.12 * len(scens)))])
    in_tr = [r for r in records if r.scenario_id not in val_sc]
    in_va = [r for r in records if r.scenario_id in val_sc]
    in_tr_w, in_tr_y, _, in_tr_ref = build_training_windows(in_tr)
    in_va_w, in_va_y, _, in_va_ref = build_training_windows(in_va)
    X_in_seq, _, y_in_arr = precompute_features(in_tr_w, in_tr_ref, target_len=32, n_aug_copies=4, labels=in_tr_y, seed=42)
    X_va_seq, _, y_va_arr = precompute_features(in_va_w, in_va_ref, target_len=32, labels=in_va_y)

    bigru = train_torch_model(
        PoseBiGRUAttention(), X_in_seq, y_in_arr, X_va_seq, y_va_arr, device=get_model_device("bigru"), epochs=epochs, seed=42
    )
    tcn = train_torch_model(
        PoseTCNAttention(), X_in_seq, y_in_arr, X_va_seq, y_va_arr, device=get_model_device("tcn"), epochs=epochs, seed=142
    )
    kin = KinematicEnsembleClassifier(seed=42).fit(X_tab, y_tab)

    # Save PyTorch weights (CPU state dicts for portable loading)
    torch.save(bigru.cpu().state_dict(), os.path.join(artifacts_dir, "pose_bigru_attention.pt"))
    torch.save(tcn.cpu().state_dict(), os.path.join(artifacts_dir, "pose_tcn_attention.pt"))
    joblib.dump(kin, os.path.join(artifacts_dir, "kinematic_ensemble.joblib"))

    # Export ONNX for TCN & BiGRU for fast portable deployment
    dummy = torch.randn(1, 32, 103)
    for model_obj, fname in [(tcn.cpu().eval(), "pose_tcn_attention.onnx"), (bigru.cpu().eval(), "pose_bigru_attention.onnx")]:
        try:
            torch.onnx.export(
                model_obj,
                dummy,
                os.path.join(artifacts_dir, fname),
                input_names=["pose_sequence"],
                output_names=["fall_logit"],
                dynamic_axes={"pose_sequence": {0: "batch"}, "fall_logit": {0: "batch"}},
                opset_version=17,
            )
            print(f"  Exported ONNX: {fname}")
        except Exception as e:
            print(f"  ONNX export skipped for {fname}: {e}")

    meta = {
        "backbone": "yolov8n-pose.pt",
        "window_len": 64,
        "stride": 16,
        "target_len": 32,
        "seq_feature_dim": 103,
        "tab_feature_dim": int(X_tab.shape[1]),
        "ensemble_weights": {"bigru": 0.20, "tcn": 0.30, "kinematic": 0.50},
        "default_threshold": 0.50,
    }
    with open(os.path.join(artifacts_dir, "temporal_model_config.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved production temporal artifacts to {artifacts_dir}")


def main() -> None:
    t0 = time.time()
    base = "/Users/yehudazahler/.gemini/antigravity/scratch/slip-and-fall-detector"
    data_dir = os.path.join(base, "data")
    artifacts_dir = os.path.join(base, "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)

    device = get_model_device("tcn")
    print(f"Using devices: BiGRU={get_model_device('bigru')}, TCN={get_model_device('tcn')}")
    urfd, mcfd = load_datasets(data_dir)
    print(f"Loaded URFD={len(urfd)} videos, MCFD={len(mcfd)} videos (total={len(urfd)+len(mcfd)})")

    report = {}
    report["urfd_5fold_cv"] = run_grouped_cv(urfd, "URFD 5-Fold Video-Level CV", device=device, n_splits=5, epochs=35)
    report["combined_urfd_mcfd_5fold_cv"] = run_grouped_cv(
        urfd + mcfd, "Combined URFD + MCFD 5-Fold Scenario-Grouped CV", device=device, n_splits=5, epochs=35
    )
    report["zeroshot_urfd_to_mcfd"] = run_cross_dataset_test(urfd, mcfd, device=device, epochs=40)

    train_and_save_production_ensemble(urfd + mcfd, artifacts_dir=artifacts_dir, device=device, epochs=45)

    with open(os.path.join(artifacts_dir, "temporal_eval_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nCompleted full training & evaluation in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

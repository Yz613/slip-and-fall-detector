"""Train & rigorously validate the 6-Dataset Slip-and-Fall Detection Ensemble.

Datasets combined (~825 real videos across 6 independent benchmarks):
  1. URFD (70 videos)
  2. MCFD (192 multi-camera videos, 24 scenarios)
  3. CAUCAFall (100 videos, 10 subjects)
  4. GMDCSA24 (160 videos, 4 subjects)
  5. Le2i (130 annotated videos, 4 rooms)
  6. University of Essex (~170 labeled fall & hard-negative posture clips)

Evaluations (ZERO scenario/video leakage):
  A. Unified 6-Dataset 5-Fold Scenario-Grouped CV (Overall + Per-Dataset breakdown)
  B. Leave-One-Dataset-Out (LODO) Zero-Shot Cross-Dataset Generalization
     (Train on 5 datasets -> Test zero-shot on completely unseen URFD, CAUCAFall, GMDCSA24, Le2i!)
  C. Final Production Model Export (BiGRU-Attn + TCN-Attn + KinematicEnsemble)
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from typing import Dict, List, Tuple

import joblib
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold

from .data_loader import (
    VideoRecord,
    build_multidataset_windows,
    fps_scaled_windows,
    load_all_datasets,
)
from .features import estimate_reference_scale, extract_sequence_features
from .models import KinematicEnsembleClassifier, PoseBiGRUAttention, PoseTCNAttention
from .train_temporal import (
    compute_metrics,
    get_model_device,
    precompute_features,
    train_torch_model,
)


def precompute_video_eval_cache(
    records: List[VideoRecord], target_len: int = 32
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Precompute sliding-window (X_seq, X_tab) per video once for fast CV & LODO evaluation."""
    cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for rec in records:
        s_ref, floor_y, _ = estimate_reference_scale(rec.keypoints)
        wins = fps_scaled_windows(rec, win_sec=2.2, stride_sec=0.55, min_vis_frac=0.45)
        seqs, tabs = [], []
        for _, _, w in wins:
            sq, tb = extract_sequence_features(w, target_len=target_len, s_ref=s_ref, floor_y=floor_y)
            seqs.append(sq)
            tabs.append(tb)
        cache[rec.video_id] = (np.stack(seqs, axis=0), np.stack(tabs, axis=0))
    return cache


def score_from_cache(
    X_seq: np.ndarray,
    X_tab: np.ndarray,
    bigru: torch.nn.Module,
    tcn: torch.nn.Module,
    kin: KinematicEnsembleClassifier,
) -> Dict[str, float]:
    with torch.no_grad():
        d_gru = next(bigru.parameters()).device
        d_tcn = next(tcn.parameters()).device
        p_bigru = torch.sigmoid(bigru(torch.from_numpy(X_seq).to(d_gru))).cpu().numpy()
        p_tcn = torch.sigmoid(tcn(torch.from_numpy(X_seq).to(d_tcn))).cpu().numpy()
    p_kin = kin.predict_proba(X_tab)
    p_ens = 0.25 * p_bigru + 0.30 * p_tcn + 0.45 * p_kin

    def agg(probs: np.ndarray) -> float:
        if len(probs) == 1:
            return float(probs[0])
        return float(np.max(0.5 * (probs[:-1] + probs[1:])))

    return {
        "bigru": agg(p_bigru),
        "tcn": agg(p_tcn),
        "kinematic": agg(p_kin),
        "ensemble": agg(p_ens),
    }


def _fit_ensemble_on_records(
    train_recs: List[VideoRecord],
    per_vid_wins: Dict[str, Tuple[List[np.ndarray], List[int], List[Tuple[float, float]]]],
    epochs: int = 35,
    seed: int = 42,
    n_aug: int = 2,
) -> Tuple[PoseBiGRUAttention, PoseTCNAttention, KinematicEnsembleClassifier]:
    # Split 12% of training scenarios for neural early stopping (never touches test!)
    scens = sorted(set(r.scenario_id for r in train_recs))
    rng = np.random.default_rng(seed + 500)
    rng.shuffle(scens)
    n_val = max(4, int(0.12 * len(scens)))
    val_sc = set(scens[:n_val])

    def gather(recs: List[VideoRecord]):
        ws, wys, wrs = [], [], []
        for r in recs:
            w, wy, wr = per_vid_wins[r.video_id]
            ws.extend(w); wys.extend(wy); wrs.extend(wr)
        return ws, wys, wrs

    in_tr = [r for r in train_recs if r.scenario_id not in val_sc]
    in_va = [r for r in train_recs if r.scenario_id in val_sc]
    tr_w, tr_y, tr_r = gather(in_tr)
    va_w, va_y, va_r = gather(in_va)

    X_tr_seq, X_tr_tab, y_tr_arr = precompute_features(tr_w, tr_r, target_len=32, n_aug_copies=n_aug, labels=tr_y, seed=seed)
    X_va_seq, X_va_tab, y_va_arr = precompute_features(va_w, va_r, target_len=32, n_aug_copies=0, labels=va_y)

    bigru = train_torch_model(
        PoseBiGRUAttention(in_dim=103, hidden_dim=128, num_layers=2, dropout=0.3),
        X_tr_seq, y_tr_arr, X_va_seq, y_va_arr,
        device=get_model_device("bigru"), epochs=epochs, batch_size=128, seed=seed,
    )
    tcn = train_torch_model(
        PoseTCNAttention(in_dim=103, channels=128, dilations=(1, 2, 4, 8), dropout=0.3),
        X_tr_seq, y_tr_arr, X_va_seq, y_va_arr,
        device=get_model_device("tcn"), epochs=epochs, batch_size=128, seed=seed + 100,
    )
    X_tab_all = np.vstack([X_tr_tab, X_va_tab])
    y_tab_all = np.concatenate([y_tr_arr, y_va_arr])
    kin = KinematicEnsembleClassifier(seed=seed).fit(X_tab_all, y_tab_all)
    return bigru, tcn, kin


def main() -> None:
    t0 = time.time()
    base = "/Users/yehudazahler/.gemini/antigravity/scratch/slip-and-fall-detector"
    data_dir = os.path.join(base, "data")
    artifacts_dir = os.path.join(base, "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)

    records = load_all_datasets(data_dir)
    ds_counts = Counter((r.dataset, r.label) for r in records)
    print(f"Loaded {len(records)} total videos across {len(set(r.dataset for r in records))} datasets:")
    for ds in sorted(set(r.dataset for r in records)):
        nf = ds_counts[(ds, 1)]
        na = ds_counts[(ds, 0)]
        nsc = len(set(r.scenario_id for r in records if r.dataset == ds))
        print(f"  {ds:10s}: total={nf+na:3d} (Fall={nf:3d}, ADL={na:3d}, scenarios={nsc:3d})")

    print("\nPrecomputing per-video training & evaluation windows (strictly per-video, zero leakage)...")
    t_pre = time.time()
    per_vid_wins = {}
    for rec in records:
        w, wy, _, wr = build_multidataset_windows([rec], target_len=32)
        per_vid_wins[rec.video_id] = (w, wy, wr)
    eval_cache = precompute_video_eval_cache(records, target_len=32)
    print(f"Precomputed cache for {len(records)} videos in {time.time() - t_pre:.1f}s")

    # =========================================================================
    # A. Unified 6-Dataset 5-Fold Scenario-Grouped CV
    # =========================================================================
    y_vid = np.array([r.label for r in records])
    g_vid = np.array([r.scenario_id for r in records])
    ds_vid = np.array([r.dataset for r in records])

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof = {k: np.zeros(len(records), dtype=np.float32) for k in ("bigru", "tcn", "kinematic", "ensemble")}

    print(f"\n================ 6-DATASET 5-FOLD SCENARIO-GROUPED CV ({len(records)} videos) ================")
    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(records, y_vid, g_vid)):
        assert set(g_vid[tr_idx]).isdisjoint(set(g_vid[te_idx])), f"Leakage in fold {fold}!"
        tr_recs = [records[i] for i in tr_idx]
        bigru, tcn, kin = _fit_ensemble_on_records(tr_recs, per_vid_wins, epochs=32, seed=42 + fold, n_aug=1)
        for i in te_idx:
            X_sq, X_tb = eval_cache[records[i].video_id]
            sc = score_from_cache(X_sq, X_tb, bigru, tcn, kin)
            for k in oof:
                oof[k][i] = sc[k]
        fm = compute_metrics(y_vid[te_idx], oof["ensemble"][te_idx], thresh=0.5)
        print(
            f"  Fold {fold+1}/5 (n={len(te_idx)}): Acc={fm['accuracy']*100:.2f}%, "
            f"BalAcc={fm['balanced_accuracy']*100:.2f}%, F1={fm['f1']*100:.2f}%, AUC={fm['roc_auc']:.4f}"
        )

    report: Dict[str, object] = {"overall_6dataset_5fold_cv": {}, "per_dataset_in_6dataset_cv": {}, "lodo_zeroshot": {}}
    print("\n--- Overall 6-Dataset Out-of-Fold Summary (ZERO scenario overlap) ---")
    for k in ("bigru", "tcn", "kinematic", "ensemble"):
        m = compute_metrics(y_vid, oof[k], thresh=0.5)
        report["overall_6dataset_5fold_cv"][k] = m
        print(
            f"  {k:10s}: Acc={m['accuracy']*100:6.2f}% | BalAcc={m['balanced_accuracy']*100:6.2f}% | "
            f"P={m['precision']*100:6.2f}% | R={m['recall']*100:6.2f}% | Spec={m['specificity']*100:6.2f}% | "
            f"F1={m['f1']*100:6.2f}% | AUC={m['roc_auc']:.4f} | CM=[TN={m['tn']}, FP={m['fp']}, FN={m['fn']}, TP={m['tp']}]"
        )

    print("\n--- Per-Dataset Breakdown inside 6-Dataset 5-Fold CV (Ensemble) ---")
    for ds in sorted(set(ds_vid)):
        mask = ds_vid == ds
        m = compute_metrics(y_vid[mask], oof["ensemble"][mask], thresh=0.5)
        report["per_dataset_in_6dataset_cv"][ds] = m
        print(
            f"  {ds:10s} (n={int(mask.sum()):3d}): Acc={m['accuracy']*100:6.2f}% | BalAcc={m['balanced_accuracy']*100:6.2f}% | "
            f"P={m['precision']*100:6.2f}% | R={m['recall']*100:6.2f}% | Spec={m['specificity']*100:6.2f}% | "
            f"F1={m['f1']*100:6.2f}% | AUC={m['roc_auc']:.4f}"
        )

    # =========================================================================
    # B. Leave-One-Dataset-Out (LODO) Zero-Shot Generalization
    # =========================================================================
    print("\n================ LEAVE-ONE-DATASET-OUT ZERO-SHOT GENERALIZATION ================")
    for holdout_ds in ("URFD", "CAUCAFall", "GMDCSA24", "Le2i"):
        tr_recs = [r for r in records if r.dataset != holdout_ds]
        te_recs = [r for r in records if r.dataset == holdout_ds]
        if not te_recs:
            continue
        bigru, tcn, kin = _fit_ensemble_on_records(tr_recs, per_vid_wins, epochs=32, seed=77, n_aug=1)
        y_te = np.array([r.label for r in te_recs])
        p_te = np.array([
            score_from_cache(*eval_cache[r.video_id], bigru, tcn, kin)["ensemble"]
            for r in te_recs
        ], dtype=np.float32)
        m = compute_metrics(y_te, p_te, thresh=0.5)
        report["lodo_zeroshot"][holdout_ds] = m
        print(
            f"  Zero-Shot -> {holdout_ds:10s} (n={len(te_recs):3d}): Acc={m['accuracy']*100:6.2f}% | "
            f"BalAcc={m['balanced_accuracy']*100:6.2f}% | P={m['precision']*100:6.2f}% | "
            f"R={m['recall']*100:6.2f}% | Spec={m['specificity']*100:6.2f}% | F1={m['f1']*100:6.2f}% | AUC={m['roc_auc']:.4f}"
        )

    # =========================================================================
    # C. Train & Save Upgraded 6-Dataset Production Ensemble
    # =========================================================================
    print(f"\n================ TRAINING FINAL 6-DATASET PRODUCTION ENSEMBLE ({len(records)} videos) ================")
    bigru_f, tcn_f, kin_f = _fit_ensemble_on_records(records, per_vid_wins, epochs=45, seed=42, n_aug=2)
    torch.save(bigru_f.cpu().state_dict(), os.path.join(artifacts_dir, "pose_bigru_attention.pt"))
    torch.save(tcn_f.cpu().state_dict(), os.path.join(artifacts_dir, "pose_tcn_attention.pt"))
    joblib.dump(kin_f, os.path.join(artifacts_dir, "kinematic_ensemble.joblib"))

    cfg = {
        "backbone": "yolov8n-pose.pt",
        "trained_datasets": sorted(set(r.dataset for r in records)),
        "total_training_videos": len(records),
        "window_sec": 2.2,
        "stride_sec": 0.55,
        "window_len": 64,
        "stride": 16,
        "target_len": 32,
        "seq_feature_dim": 103,
        "ensemble_weights": {"bigru": 0.25, "tcn": 0.30, "kinematic": 0.45},
        "default_threshold": 0.50,
    }
    with open(os.path.join(artifacts_dir, "temporal_model_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(artifacts_dir, "multidataset_eval_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved upgraded 6-dataset production artifacts in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()

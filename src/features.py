"""Scale-invariant COCO-17 pose preprocessing, biomechanical kinematics, and augmentations.

COCO-17 keypoint indices:
  0: nose, 1: left_eye, 2: right_eye, 3: left_ear, 4: right_ear,
  5: left_shoulder, 6: right_shoulder, 7: left_elbow, 8: right_elbow,
  9: left_wrist, 10: right_wrist, 11: left_hip, 12: right_hip,
  13: left_knee, 14: right_knee, 15: left_ankle, 16: right_ankle
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

# Left-right symmetric pairs in COCO-17 for horizontal flip augmentation
COCO_FLIP_PAIRS = [
    (1, 2), (3, 4), (5, 6), (7, 8),
    (9, 10), (11, 12), (13, 14), (15, 16),
]

HEAD_IDXS = [0, 1, 2, 3, 4]
SHOULDER_IDXS = [5, 6]
HIP_IDXS = [11, 12]
KNEE_IDXS = [13, 14]
ANKLE_IDXS = [15, 16]
TORSO_IDXS = [5, 6, 11, 12]


def interpolate_missing_keypoints(kpts: np.ndarray, min_conf: float = 0.15) -> np.ndarray:
    """Linearly interpolate missing/low-confidence keypoints across time.

    Args:
        kpts: (T, 17, 3) float array of [x, y, conf].
        min_conf: confidence threshold below which a joint is treated as missing.

    Returns:
        Cleaned (T, 17, 3) float32 array with gaps smoothly interpolated.
    """
    out = np.array(kpts, dtype=np.float32, copy=True)
    T = out.shape[0]
    if T == 0:
        return out
    t_grid = np.arange(T, dtype=np.float32)
    for j in range(17):
        valid = (out[:, j, 2] >= min_conf) & ((out[:, j, 0] > 0) | (out[:, j, 1] > 0))
        n_valid = int(valid.sum())
        if n_valid == 0:
            out[:, j, :] = 0.0
        elif n_valid < T:
            vt = t_grid[valid]
            out[:, j, 0] = np.interp(t_grid, vt, out[valid, j, 0])
            out[:, j, 1] = np.interp(t_grid, vt, out[valid, j, 1])
            # Keep original low confidence for interpolated entries so the model knows they were imputed
    return out


def smooth_keypoints(kpts: np.ndarray, kernel: int = 3) -> np.ndarray:
    """Light moving-average smoothing on (x, y) to reduce pose-detector jitter."""
    if kernel <= 1 or len(kpts) < kernel:
        return kpts
    out = kpts.copy()
    pad = kernel // 2
    for c in (0, 1):
        padded = np.pad(out[:, :, c], ((pad, pad), (0, 0)), mode="edge")
        cs = np.cumsum(np.vstack([np.zeros((1, 17), dtype=np.float32), padded]), axis=0)
        out[:, :, c] = (cs[kernel:] - cs[:-kernel]) / float(kernel)
    return out


def resample_sequence(kpts: np.ndarray, target_len: int = 32) -> np.ndarray:
    """Temporally resample a (T, 17, 3) keypoint sequence to (target_len, 17, 3)."""
    T = len(kpts)
    if T == target_len:
        return kpts.astype(np.float32, copy=True)
    if T == 0:
        return np.zeros((target_len, 17, 3), dtype=np.float32)
    if T == 1:
        return np.repeat(kpts.astype(np.float32), target_len, axis=0)
    src = np.linspace(0.0, T - 1, T, dtype=np.float32)
    dst = np.linspace(0.0, T - 1, target_len, dtype=np.float32)
    out = np.empty((target_len, 17, 3), dtype=np.float32)
    for j in range(17):
        for c in range(3):
            out[:, j, c] = np.interp(dst, src, kpts[:, j, c])
    return out


def estimate_reference_scale(kpts: np.ndarray, min_conf: float = 0.15) -> tuple[float, float, float]:
    """Estimate scale-invariant upright reference height S_ref and floor y-level from a sequence.

    Using max(bbox_h, bbox_w) at the 90th percentile preserves the true scale of the person
    even if they are lying horizontal (when width ~ full body length, height shrinks!).

    Returns:
        (s_ref, floor_y, root_x_median)
    """
    T = len(kpts)
    extents = []
    bottom_ys = []
    center_xs = []
    for t in range(T):
        k = kpts[t]
        valid = (k[:, 2] >= min_conf) & ((k[:, 0] > 0) | (k[:, 1] > 0))
        if valid.sum() >= 4:
            xs = k[valid, 0]
            ys = k[valid, 1]
            w = float(xs.max() - xs.min())
            h = float(ys.max() - ys.min())
            extents.append(max(h, w, 1.0))
            bottom_ys.append(float(ys.max()))
            center_xs.append(float(np.median(xs)))
    if not extents:
        return 100.0, 240.0, 320.0
    s_ref = float(np.percentile(extents, 90))
    s_ref = max(s_ref, 20.0)
    floor_y = float(np.percentile(bottom_ys, 90))
    root_x = float(np.median(center_xs))
    return s_ref, floor_y, root_x


def _weighted_part(k: np.ndarray, idxs: list[int], min_conf: float = 0.1) -> tuple[np.ndarray, float]:
    sub = k[idxs]
    w = np.where((sub[:, 2] >= min_conf) & ((sub[:, 0] > 0) | (sub[:, 1] > 0)), sub[:, 2], 0.0)
    sw = float(w.sum())
    if sw <= 1e-6:
        return np.zeros(2, dtype=np.float32), 0.0
    xy = (sub[:, :2] * w[:, None]).sum(axis=0) / sw
    return xy.astype(np.float32), float(w.mean())


def extract_sequence_features(
    raw_kpts: np.ndarray,
    target_len: int = 32,
    s_ref: float | None = None,
    floor_y: float | None = None,
    min_conf: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Build rich per-frame sequence tensor AND fixed-length biomechanical summary vector.

    Args:
        raw_kpts: (T, 17, 3) raw pixel keypoints [x, y, conf] from YOLO-Pose.
        target_len: temporal length of output sequence tensor (default 32).
        s_ref: optional pre-computed reference person height (pixels) from longer track.
        floor_y: optional pre-computed floor y-level (pixels) from longer track.

    Returns:
        seq_feat: (target_len, D_seq) float32 tensor for deep temporal models (BiGRU, TCN).
                  D_seq = 17*3 (norm coords + conf) + 17*2 (velocities) + 18 (biomechanics) = 103.
        summary_feat: (D_tab,) float32 tabular summary vector for GBDT / ensemble models.
    """
    kpts = interpolate_missing_keypoints(raw_kpts, min_conf=min_conf)
    kpts = smooth_keypoints(kpts, kernel=3)
    kpts = resample_sequence(kpts, target_len=target_len)

    est_s, est_floor, _ = estimate_reference_scale(kpts, min_conf=min_conf)
    S = max(float(s_ref) if (s_ref is not None and s_ref > 20.0) else est_s, 20.0)
    Fy = float(floor_y) if floor_y is not None else est_floor

    T = target_len
    norm_xy = np.zeros((T, 17, 2), dtype=np.float32)
    confs = np.clip(kpts[:, :, 2], 0.0, 1.0).astype(np.float32)

    # Per-frame biomechanical signals (18 features)
    bio = np.zeros((T, 18), dtype=np.float32)
    valid_frame = np.zeros(T, dtype=np.float32)

    prev_hip_xy = None
    prev_head_xy = None
    prev_cx_xy = None

    hip_ys = np.zeros(T, dtype=np.float32)
    head_ys = np.zeros(T, dtype=np.float32)
    cent_ys = np.zeros(T, dtype=np.float32)
    cent_xs = np.zeros(T, dtype=np.float32)
    torso_angles = np.zeros(T, dtype=np.float32)
    aspect_ratios = np.zeros(T, dtype=np.float32)
    h_ratios = np.zeros(T, dtype=np.float32)
    w_ratios = np.zeros(T, dtype=np.float32)
    head_hip_dy = np.zeros(T, dtype=np.float32)
    head_above_floor = np.zeros(T, dtype=np.float32)
    hip_above_floor = np.zeros(T, dtype=np.float32)
    vis_frac = np.zeros(T, dtype=np.float32)
    mean_conf = np.zeros(T, dtype=np.float32)

    for t in range(T):
        k = kpts[t]
        valid = (k[:, 2] >= min_conf) & ((k[:, 0] > 0) | (k[:, 1] > 0))
        n_v = int(valid.sum())
        vis_frac[t] = n_v / 17.0
        mean_conf[t] = float(k[:, 2].mean())

        if n_v < 3:
            if t > 0:
                hip_ys[t] = hip_ys[t - 1]
                head_ys[t] = head_ys[t - 1]
                cent_ys[t] = cent_ys[t - 1]
                cent_xs[t] = cent_xs[t - 1]
                torso_angles[t] = torso_angles[t - 1]
                aspect_ratios[t] = aspect_ratios[t - 1]
                h_ratios[t] = h_ratios[t - 1]
                w_ratios[t] = w_ratios[t - 1]
                head_hip_dy[t] = head_hip_dy[t - 1]
                head_above_floor[t] = head_above_floor[t - 1]
                hip_above_floor[t] = hip_above_floor[t - 1]
            continue

        valid_frame[t] = 1.0
        xs = k[valid, 0]
        ys = k[valid, 1]
        w = max(float(xs.max() - xs.min()), 1.0)
        h = max(float(ys.max() - ys.min()), 1.0)
        cx = float(xs.mean())
        cy = float(ys.mean())

        sh_xy, sh_c = _weighted_part(k, SHOULDER_IDXS, min_conf=0.08)
        hp_xy, hp_c = _weighted_part(k, HIP_IDXS, min_conf=0.08)
        hd_xy, hd_c = _weighted_part(k, HEAD_IDXS, min_conf=0.08)
        ak_xy, ak_c = _weighted_part(k, ANKLE_IDXS, min_conf=0.08)

        root = hp_xy if hp_c > 0 else np.array([cx, cy], dtype=np.float32)
        if hd_c <= 0:
            hd_xy = sh_xy if sh_c > 0 else np.array([cx, float(ys.min())], dtype=np.float32)
        if sh_c <= 0:
            sh_xy = hd_xy

        # Scale- & translation-normalized skeleton coordinates relative to root
        norm_xy[t, :, 0] = np.clip((k[:, 0] - root[0]) / S, -2.5, 2.5)
        norm_xy[t, :, 1] = np.clip((k[:, 1] - root[1]) / S, -2.5, 2.5)
        # Zero-out truly invisible joints
        norm_xy[t, ~valid, :] = 0.0

        # Torso tilt angle from vertical (0 = upright, pi/2 = horizontal, >pi/2 = inverted)
        dx = float(abs(sh_xy[0] - root[0]))
        dy = float(root[1] - sh_xy[1])  # positive when shoulders above hips (image y grows down)
        ang = float(np.arctan2(dx, dy))  # radians in [0, pi]
        torso_angles[t] = ang

        ar = np.clip(h / w, 0.1, 6.0)
        aspect_ratios[t] = ar
        h_ratios[t] = np.clip(h / S, 0.0, 2.0)
        w_ratios[t] = np.clip(w / S, 0.0, 2.0)

        hip_ys[t] = root[1] / S
        head_ys[t] = hd_xy[1] / S
        cent_ys[t] = cy / S
        cent_xs[t] = cx / S
        # Positive when head is above hips; near 0 or negative when fallen/horizontal
        head_hip_dy[t] = np.clip((root[1] - hd_xy[1]) / S, -1.0, 1.2)
        # Height above estimated floor (positive = above floor; ~0 = on floor)
        local_floor = max(Fy, float(ak_xy[1]) if ak_c > 0 else Fy)
        head_above_floor[t] = np.clip((local_floor - hd_xy[1]) / S, -0.3, 1.5)
        hip_above_floor[t] = np.clip((local_floor - root[1]) / S, -0.3, 1.5)

    # Backward-fill & forward-fill biomechanical arrays so leading/trailing empty frames
    # NEVER produce fake 0.0 aspect-ratios or fake teleportation velocity spikes!
    vf_mask = valid_frame > 0.5
    if vf_mask.any():
        valid_idxs = np.where(vf_mask)[0]
        all_idxs = np.arange(T)
        for arr in (
            hip_ys, head_ys, cent_ys, cent_xs, torso_angles,
            aspect_ratios, h_ratios, w_ratios, head_hip_dy,
            head_above_floor, hip_above_floor,
        ):
            arr[:] = np.interp(all_idxs, valid_idxs, arr[valid_idxs]).astype(np.float32)
            # 3-point median filter removes 1-frame pose detector ID-swap / chair glitches
            # while preserving 10-30 frame real human slip-and-fall kinematics
            arr[:] = median_filter(arr, size=3, mode="nearest").astype(np.float32)
    else:
        # Completely empty window -> neutral non-fall defaults
        aspect_ratios[:] = 2.0
        h_ratios[:] = 1.0
        w_ratios[:] = 0.5
        head_hip_dy[:] = 0.4
        head_above_floor[:] = 0.9
        hip_above_floor[:] = 0.5

    # First & second derivatives (downward y velocity is POSITIVE since image y increases downward)
    v_hip_y = np.gradient(hip_ys)
    v_head_y = np.gradient(head_ys)
    v_cent_y = np.gradient(cent_ys)
    v_cent_x = np.gradient(cent_xs)
    d_angle = np.gradient(torso_angles)
    d_hratio = np.gradient(h_ratios)

    # Zero out velocities across invalid/empty frame boundaries to eliminate re-entry spikes!
    adj_valid = np.zeros(T, dtype=bool)
    if T >= 2:
        adj_valid[1:] = vf_mask[1:] & vf_mask[:-1]
        adj_valid[0] = vf_mask[0] & vf_mask[1]
    for v_arr in (v_hip_y, v_head_y, v_cent_y, v_cent_x, d_angle, d_hratio):
        v_arr[~adj_valid] = 0.0
    a_cent_y = np.gradient(v_cent_y)
    a_cent_y[~adj_valid] = 0.0
    speed = np.sqrt(v_cent_x**2 + v_cent_y**2)

    # Joint-level normalized velocities (masked on empty frames)
    vel_xy = np.gradient(norm_xy, axis=0).astype(np.float32)
    vel_xy[~adj_valid] = 0.0
    vel_xy = np.clip(vel_xy, -1.0, 1.0)

    # Pack 18 biomechanical channels per frame
    bio[:, 0] = np.log(np.clip(aspect_ratios, 0.1, 6.0))
    bio[:, 1] = h_ratios
    bio[:, 2] = w_ratios
    bio[:, 3] = torso_angles / np.pi
    bio[:, 4] = np.cos(torso_angles)
    bio[:, 5] = np.sin(torso_angles)
    bio[:, 6] = head_hip_dy
    bio[:, 7] = head_above_floor
    bio[:, 8] = hip_above_floor
    bio[:, 9] = np.clip(v_hip_y, -1.0, 1.0)
    bio[:, 10] = np.clip(v_head_y, -1.0, 1.0)
    bio[:, 11] = np.clip(v_cent_y, -1.0, 1.0)
    bio[:, 12] = np.clip(a_cent_y, -1.5, 1.5)
    bio[:, 13] = np.clip(d_angle, -1.5, 1.5)
    bio[:, 14] = np.clip(d_hratio, -1.0, 1.0)
    bio[:, 15] = np.clip(speed, 0.0, 1.5)
    bio[:, 16] = vis_frac
    bio[:, 17] = mean_conf

    # Sequence feature tensor: (T, 51 + 34 + 18) = (T, 103)
    kpt_flat = np.concatenate([norm_xy, confs[:, :, None]], axis=-1).reshape(T, 51)
    vel_flat = vel_xy.reshape(T, 34)
    seq_feat = np.concatenate([kpt_flat, vel_flat, bio], axis=-1).astype(np.float32)
    seq_feat = np.nan_to_num(seq_feat, nan=0.0, posinf=0.0, neginf=0.0)

    # Build rich tabular biomechanical summary vector for GBDT / ensemble
    summary = _build_tabular_summary(
        aspect_ratios=aspect_ratios,
        h_ratios=h_ratios,
        w_ratios=w_ratios,
        torso_angles=torso_angles,
        head_hip_dy=head_hip_dy,
        head_above_floor=head_above_floor,
        hip_above_floor=hip_above_floor,
        v_hip_y=v_hip_y,
        v_head_y=v_head_y,
        v_cent_y=v_cent_y,
        a_cent_y=a_cent_y,
        d_angle=d_angle,
        d_hratio=d_hratio,
        speed=speed,
        vis_frac=vis_frac,
        mean_conf=mean_conf,
    )
    return seq_feat, summary


def _build_tabular_summary(**s: np.ndarray) -> np.ndarray:
    """Summarize temporal kinematics into a highly discriminative tabular feature vector."""
    T = len(s["h_ratios"])
    q1 = max(1, T // 3)
    q2 = max(q1 + 1, (2 * T) // 3)

    feats = []

    # Core statistical descriptors for each key signal
    for name in [
        "aspect_ratios", "h_ratios", "w_ratios", "torso_angles",
        "head_hip_dy", "head_above_floor", "hip_above_floor",
        "v_hip_y", "v_head_y", "v_cent_y", "a_cent_y", "d_angle", "d_hratio", "speed",
    ]:
        arr = s[name]
        feats.extend([
            float(np.min(arr)),
            float(np.max(arr)),
            float(np.mean(arr)),
            float(np.std(arr)),
            float(np.percentile(arr, 10)),
            float(np.percentile(arr, 90)),
            # Pre vs Mid vs Post trajectory comparison (captures falling transition!)
            float(np.mean(arr[:q1])),
            float(np.mean(arr[q1:q2])),
            float(np.mean(arr[q2:])),
            float(np.mean(arr[q2:]) - np.mean(arr[:q1])),
        ])

    # Explicit fall-dynamics interaction signatures:
    # 1. Total vertical drop of head & hip from peak height to minimum height
    head_drop = float(np.max(s["head_above_floor"]) - np.min(s["head_above_floor"]))
    hip_drop = float(np.max(s["hip_above_floor"]) - np.min(s["hip_above_floor"]))
    h_ratio_drop = float(np.max(s["h_ratios"]) - np.min(s["h_ratios"]))
    ar_drop = float(np.max(s["aspect_ratios"]) - np.min(s["aspect_ratios"]))
    angle_swing = float(np.max(s["torso_angles"]) - np.min(s["torso_angles"]))

    # 2. Peak downward velocity & impact deceleration
    peak_vy_idx = int(np.argmax(s["v_head_y"]))
    peak_vy = float(s["v_head_y"][peak_vy_idx])
    peak_hip_vy = float(np.max(s["v_hip_y"]))
    peak_impact_acc = float(np.max(np.abs(s["a_cent_y"])))

    # 3. Post-peak-velocity state (after the fast drop, is the person horizontal & still on the floor?)
    after = slice(min(peak_vy_idx + 2, T - 1), T)
    post_angle = float(np.mean(s["torso_angles"][after]))
    post_ar = float(np.mean(s["aspect_ratios"][after]))
    post_head_floor = float(np.mean(s["head_above_floor"][after]))
    post_hip_floor = float(np.mean(s["hip_above_floor"][after]))
    post_speed = float(np.mean(s["speed"][after]))
    post_head_hip_dy = float(np.mean(s["head_hip_dy"][after]))

    # 4. Pre-peak-velocity state (was the person upright before dropping?)
    before = slice(0, max(peak_vy_idx, 1))
    pre_angle = float(np.mean(s["torso_angles"][before]))
    pre_ar = float(np.mean(s["aspect_ratios"][before]))
    pre_head_floor = float(np.mean(s["head_above_floor"][before]))

    # 5. Sustained horizontal / floor dwell fractions
    frac_horiz_ar = float(np.mean(s["aspect_ratios"] < 0.95))
    frac_horiz_ang = float(np.mean(s["torso_angles"] > np.radians(50.0)))
    frac_low_head = float(np.mean(s["head_above_floor"] < 0.45))
    frac_low_hip = float(np.mean(s["hip_above_floor"] < 0.35))
    frac_combined_prone = float(
        np.mean((s["aspect_ratios"] < 1.05) & (s["head_above_floor"] < 0.50))
    )

    # 6. Sharpest short-horizon height drop (over ~5 steps = ~0.35s)
    step = max(2, T // 6)
    max_short_head_drop = float(np.max(s["head_above_floor"][:-step] - s["head_above_floor"][step:]))
    max_short_hip_drop = float(np.max(s["hip_above_floor"][:-step] - s["hip_above_floor"][step:]))
    max_short_angle_jump = float(np.max(s["torso_angles"][step:] - s["torso_angles"][:-step]))
    max_short_ar_drop = float(np.max(s["aspect_ratios"][:-step] - s["aspect_ratios"][step:]))

    # 7. Fall impulse index: fast downward speed * large angle swing * low post-fall head height
    impulse = peak_vy * angle_swing * max(0.0, 1.0 - post_head_floor)

    feats.extend([
        head_drop, hip_drop, h_ratio_drop, ar_drop, angle_swing,
        peak_vy, peak_hip_vy, peak_impact_acc, peak_vy_idx / float(T),
        post_angle, post_ar, post_head_floor, post_hip_floor, post_speed, post_head_hip_dy,
        pre_angle, pre_ar, pre_head_floor,
        post_angle - pre_angle, pre_ar - post_ar, pre_head_floor - post_head_floor,
        frac_horiz_ar, frac_horiz_ang, frac_low_head, frac_low_hip, frac_combined_prone,
        max_short_head_drop, max_short_hip_drop, max_short_angle_jump, max_short_ar_drop,
        impulse,
        float(np.mean(s["vis_frac"])), float(np.mean(s["mean_conf"])),
    ])
    return np.nan_to_num(np.array(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def augment_raw_keypoints(
    kpts: np.ndarray,
    rng: np.random.Generator,
    flip_prob: float = 0.5,
    noise_std_frac: float = 0.015,
    drop_prob: float = 0.05,
    speed_range: tuple[float, float] = (0.85, 1.15),
) -> np.ndarray:
    """Physically realistic augmentation on raw (T, 17, 3) pixel keypoints."""
    out = kpts.astype(np.float32, copy=True)
    T = len(out)
    if T < 4:
        return out

    # 1. Temporal speed / crop jitter
    speed = rng.uniform(speed_range[0], speed_range[1])
    new_T = max(8, int(round(T * speed)))
    out = resample_sequence(out, target_len=new_T)

    # Estimate scale for relative jitter
    s_ref, _, _ = estimate_reference_scale(out)

    # 2. Horizontal mirror with proper COCO left/right joint swapping
    if rng.random() < flip_prob:
        valid = (out[:, :, 2] > 0.05) & ((out[:, :, 0] > 0) | (out[:, :, 1] > 0))
        if valid.any():
            max_x = float(out[:, :, 0][valid].max()) + float(out[:, :, 0][valid].min())
            out[:, :, 0] = np.where(valid, max_x - out[:, :, 0], 0.0)
            for l_idx, r_idx in COCO_FLIP_PAIRS:
                tmp = out[:, l_idx, :].copy()
                out[:, l_idx, :] = out[:, r_idx, :]
                out[:, r_idx, :] = tmp

    # 3. Mild scale & isotropic perspective stretch (simulates different camera distances/angles)
    sx = rng.uniform(0.88, 1.12)
    sy = rng.uniform(0.92, 1.08)
    out[:, :, 0] *= sx
    out[:, :, 1] *= sy

    # 4. Gaussian keypoint jitter
    if noise_std_frac > 0:
        sigma = s_ref * noise_std_frac
        out[:, :, :2] += rng.normal(0.0, sigma, size=out[:, :, :2].shape).astype(np.float32)

    # 5. Random joint occlusion dropout
    if drop_prob > 0:
        drop_mask = rng.random(size=out[:, :, 2].shape) < drop_prob
        out[:, :, 2] = np.where(drop_mask, 0.0, out[:, :, 2])
        out[:, :, 0] = np.where(drop_mask, 0.0, out[:, :, 0])
        out[:, :, 1] = np.where(drop_mask, 0.0, out[:, :, 1])

    return out

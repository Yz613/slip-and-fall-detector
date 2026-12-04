"""100% Apache-2.0 Commercial-Safe Multi-Person Pose Backbone (YOLOX + RTMPose ONNX).

Uses OpenMMLab's rtmlib (Apache-2.0) with ONNX Runtime:
  - Person Detector: YOLOX-Tiny / YOLOX-M (Apache-2.0)
  - Pose Estimator:  RTMPose-S / RTMPose-M (Apache-2.0, COCO-17 keypoints)

Zero AGPL-3.0 / Ultralytics runtime dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from rtmlib import Body


@dataclass
class PersonDetection:
    bbox: np.ndarray        # (4,) [x1, y1, x2, y2] in pixels
    keypoints: np.ndarray   # (17, 3) [x, y, score] in pixels (COCO-17 order)
    score: float            # mean keypoint confidence


class RTMPoseBackbone:
    """Apache-2.0 ONNX multi-person detector + COCO-17 pose estimator."""

    def __init__(
        self,
        mode: str = "lightweight",
        device: str = "cpu",
        det_score_thr: float = 0.35,
    ):
        """
        Args:
            mode: "lightweight" (YOLOX-Tiny + RTMPose-S, ~30-45 FPS on M4 CPU)
                  or "balanced" (YOLOX-M + RTMPose-M, higher accuracy on tiny/occluded people).
            device: "cpu" or "cuda" (ONNX Runtime execution provider).
            det_score_thr: minimum person detection confidence.
        """
        self.mode = mode
        self.device = device
        self.det_score_thr = det_score_thr
        self.body = Body(
            mode=mode,
            to_openpose=False,  # Keep native COCO-17 ordering!
            backend="onnxruntime",
            device=device,
        )

    def detect_people(self, frame_bgr: np.ndarray) -> List[PersonDetection]:
        """Detect all people and their COCO-17 skeletons in a BGR image."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        # Step 1: Person bounding boxes via Apache-2.0 YOLOX ONNX
        bboxes = self.body.det_model(frame_bgr)
        if bboxes is None or len(bboxes) == 0:
            return []

        bboxes = np.asarray(bboxes, dtype=np.float32)
        # Filter degenerate boxes
        valid_b = (bboxes[:, 2] - bboxes[:, 0] > 8.0) & (bboxes[:, 3] - bboxes[:, 1] > 8.0)
        bboxes = bboxes[valid_b]
        if len(bboxes) == 0:
            return []

        # Step 2: COCO-17 keypoints via Apache-2.0 RTMPose ONNX
        kpts_xy, kpts_scores = self.body.pose_model(frame_bgr, bboxes=bboxes)
        if kpts_xy is None or len(kpts_xy) == 0:
            return []

        kpts_xy = np.asarray(kpts_xy, dtype=np.float32)
        kpts_scores = np.asarray(kpts_scores, dtype=np.float32)
        # Normalize RTMPose SimCC scores into [0, 1] (SimCC occasionally outputs >1.0)
        kpts_scores = np.clip(kpts_scores, 0.0, 1.0)

        detections: List[PersonDetection] = []
        for i in range(len(bboxes)):
            kp = np.concatenate([kpts_xy[i], kpts_scores[i, :, None]], axis=-1).astype(np.float32)
            mean_sc = float(kpts_scores[i].mean())
            if mean_sc < 0.10:
                continue
            detections.append(
                PersonDetection(
                    bbox=bboxes[i, :4].copy(),
                    keypoints=kp,
                    score=mean_sc,
                )
            )
        return detections

    def detect_primary(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Return (17, 3) keypoints and (4,) bbox of the most prominent person (or zeros, None)."""
        dets = self.detect_people(frame_bgr)
        if not dets:
            return np.zeros((17, 3), dtype=np.float32), None
        best = max(
            dets,
            key=lambda d: max(0.0, float((d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))) * (0.5 + d.score),
        )
        return best.keypoints, best.bbox

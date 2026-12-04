"""End-to-end verification tests on real raw URFD videos and static DeZan images."""

from __future__ import annotations

import glob
import os

from src.predict import SlipAndFallDetector


def main() -> None:
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    detector = SlipAndFallDetector(load_static=True)

    # 1. End-to-end raw RGB video test (extracts keypoints live with YOLOv8n-pose -> runs temporal ensemble!)
    raw_cases = [
        ("fall-01", True),
        ("fall-02", True),
        ("fall-25", True),
        ("adl-01", False),
        ("adl-02", False),
        ("adl-35", False),
    ]
    print("=== End-to-End Raw Video Pipeline Test (YOLOv8n-pose -> Temporal Ensemble) ===")
    correct_vid = 0
    for name, expected in raw_cases:
        folder = os.path.join(base, "data/raw_urfd", name)
        out_mp4 = os.path.join(base, "artifacts/demo_outputs", f"{name}_annotated.mp4") if name in ("fall-01", "adl-35") else None
        res = detector.predict_video(folder, fps=30.0, save_video=out_mp4)
        ok = res["is_fall"] == expected
        correct_vid += int(ok)
        print(
            f"  {name:8s} | expected={str(expected):5s} | pred={str(res['is_fall']):5s} | "
            f"prob={res['fall_probability']:.4f} | speed={res['processing_fps']:.1f} FPS | "
            f"{'PASS' if ok else 'FAIL'}"
        )
    print(f"Raw Video E2E Accuracy: {correct_vid}/{len(raw_cases)} ({100.0 * correct_vid / len(raw_cases):.1f}%)")

    # 2. End-to-end static image test on unseen DeZan validation images
    val_imgs = sorted(glob.glob(os.path.join(base, "data/dezan/extracted/fall_dataset/images/val/*.jpg")))
    sample_fall = [p for p in val_imgs if os.path.basename(p).startswith("fall")][:5]
    sample_nonfall = [p for p in val_imgs if os.path.basename(p).startswith("not fallen")][:5]
    print("\n=== End-to-End Static Image Pipeline Test (DINOv2-small + YOLOv8n-pose) ===")
    correct_img = 0
    for p, expected in [(x, True) for x in sample_fall] + [(x, False) for x in sample_nonfall]:
        res = detector.predict_image(p)
        ok = res["is_fall"] == expected
        correct_img += int(ok)
        print(
            f"  {os.path.basename(p):20s} | expected={str(expected):5s} | pred={str(res['is_fall']):5s} | "
            f"prob={res['fall_probability']:.4f} | {'PASS' if ok else 'FAIL'}"
        )
    print(f"Static Image E2E Accuracy: {correct_img}/10 ({100.0 * correct_img / 10:.1f}%)")
    assert correct_vid >= 5, f"Expected >=5/6 on raw URFD videos, got {correct_vid}/6"
    assert correct_img >= 9, f"Expected >=9/10 on DeZan val sample, got {correct_img}/10"
    print("\nALL END-TO-END TESTS PASSED!")


if __name__ == "__main__":
    main()

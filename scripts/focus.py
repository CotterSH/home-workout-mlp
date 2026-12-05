"""Post-hoc subject-selection audit. No model fitting or test file replacement."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from utils.clips import ROOT, CLASSES, clips, raw_path

CASE = "v_JumpingJack_g06_c01"
AUDIT = ROOT / "data" / "audit"


def full_x(x, left, width):
    """Return horizontal location in original-frame units for a left-trimmed view."""
    return (left + x * (width - left)) / width


def extract_views(src, row):
    import cv2
    import mediapipe as mp

    if hashlib.sha256(src.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("Expected the original two-person clip from the manifest.")
    AUDIT.mkdir(exist_ok=True)
    arrays = {}
    for name, trim in (("full", 0), ("focus", 0.25)):
        cap = cv2.VideoCapture(str(src))
        n = int(row["frames"])
        xyz = np.full((n, 33, 3), np.nan, dtype=np.float32)
        hips = np.full(n, np.nan, dtype=np.float32)
        try:
            with mp.solutions.pose.Pose(model_complexity=2, smooth_landmarks=True,
                                        min_detection_confidence=0.5,
                                        min_tracking_confidence=0.5) as pose:
                for i in range(n):
                    ok, image = cap.read()
                    if not ok:
                        raise ValueError(f"Frame {i} missing")
                    width = image.shape[1]
                    left = int(width * trim)
                    pred = pose.process(cv2.cvtColor(image[:, left:], cv2.COLOR_BGR2RGB))
                    if pred.pose_world_landmarks and pred.pose_landmarks:
                        xyz[i] = [(p.x, -p.y, p.z) for p in pred.pose_world_landmarks.landmark]
                        joints = pred.pose_landmarks.landmark
                        hips[i] = full_x((joints[23].x + joints[24].x) / 2, left, width)
        finally:
            cap.release()
        arrays[name + "_hip_x"] = hips
        if name == "full":
            with np.load(raw_path(row)) as original:
                np.testing.assert_allclose(xyz, original["xyz"], equal_nan=True, atol=1e-5)
        else:
            arrays["xyz"] = xyz
    np.savez_compressed(AUDIT / f"{CASE}.npz", **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, help="Optional source root to re-extract both views")
    args = parser.parse_args()
    row = next(r for r in clips() if raw_path(r).stem == CASE)
    if args.videos:
        extract_views(args.videos / row["file_path"], row)
    import torch
    from scripts.p3_train_mlp import ActionMLP, MODEL, RESULTS
    from scripts.p4_predict import predict

    torch.set_num_threads(1)
    model = ActionMLP()
    model.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
    model.eval()
    alternative = AUDIT / f"{CASE}.npz"
    RESULTS.mkdir(exist_ok=True)
    with np.load(alternative) as audit, (RESULTS / "subject_audit.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["view", "tracked_frames", "hip_x_median", "hip_x_min", "hip_x_max",
                         "windows", "prediction", *CLASSES])
        for mode, path in [("full", raw_path(row)), ("focus", alternative)]:
            x = audit[mode + "_hip_x"]
            count, probs = predict(model, path)
            if not count:
                raise ValueError("No usable windows for this comparison")
            result = [mode, np.isfinite(x).sum(), np.nanmedian(x), np.nanmin(x), np.nanmax(x),
                      count, CLASSES[probs.argmax()], *probs]
            writer.writerow(result)
            print(*result)


if __name__ == "__main__":
    main()

"""Classify a local video or raw .npz file using both models, without retraining."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.compare import FEATURES, distances, features, load
from scripts.p1_2_post_processing import process
from scripts.p2_create_dataset import windows
from scripts.p3_train_mlp import ActionMLP, MODEL
from utils.clips import CLASSES, clips, raw_path


def classify(xyz):
    motion = process(xyz)
    batch = windows(motion)
    if len(batch) == 0:
        raise ValueError("Need at least 30 frames and a detected pose.")
    torch.set_num_threads(1)
    model = ActionMLP()
    model.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
    model.eval()
    with torch.inference_mode():
        scores = model(torch.from_numpy(batch)).softmax(1).mean(0).numpy()
    train = [r for r in clips() if r["split"] == "train"]
    x = np.stack([features(load(raw_path(row))) for row in train])
    y = np.array([CLASSES.index(row["action"]) for row in train])
    query = features(motion)
    d = distances(x, y, query[None, :])[0]
    valid = int(np.isfinite(xyz).all(axis=(1, 2)).sum())
    return {
        "MLP": CLASSES[scores.argmax()], "centroid": CLASSES[d.argmin()],
        "frames": len(xyz), "detected": valid, "windows": len(batch),
        "MLP_scores": dict(zip(CLASSES, scores.astype(float).round(4).tolist())),
        "distances": dict(zip(CLASSES, d.round(3).tolist())),
        "features": dict(zip(FEATURES, query.round(3).tolist())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="A local .npz file with xyz, or a single exercise video")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error("Input file does not exist")
    if args.input.suffix.lower() == ".npz":
        with np.load(args.input) as source:
            xyz = source["xyz"]
    else:
        from scripts.p1_create_raw_keypoints import extract
        xyz = extract(args.input)
    try:
        result = classify(xyz)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["MLP"] != result["centroid"]:
        print("Predictions differ. Check the tracked person and the visible movement.")
    if result["detected"] < result["frames"]:
        print("Some frames required interpolation. Review pose coverage before interpreting.")


if __name__ == "__main__":
    main()

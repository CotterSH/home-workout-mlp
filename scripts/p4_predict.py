"""Predict one motion file or evaluate the fixed six-video UCF101 test set."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.p1_2_post_processing import process
from scripts.p2_create_dataset import DATASET, windows
from scripts.p3_train_mlp import ActionMLP, MODEL, RESULTS
from utils.clips import CLASSES, clips, processed_path
from utils.report import save_results


@torch.inference_mode()
def predict(model, path):
    if path.suffix == ".npz":
        with np.load(path) as data:
            motion = process(data["xyz"])
    else:
        motion = np.load(path)
    batch = windows(motion)
    if len(batch) == 0:
        return 0, None
    # One vote per video: average the class probabilities over its windows.
    probs = model(torch.from_numpy(batch)).softmax(dim=1).mean(dim=0)
    return len(batch), probs.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", nargs="?", type=Path, help="Raw .npz or processed .npy")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = ActionMLP()
    model.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
    model.eval()
    if args.clip:
        count, probs = predict(model, args.clip)
        if probs is None:
            print("Unclassified: no complete window")
            return
        print(f"{args.clip.name}: {CLASSES[probs.argmax()]} ({count} windows)")
        for label, p in zip(CLASSES, probs):
            print(f"{label}: {p:.1%}")
        return
    tests = [row for row in clips() if row["split"] == "test"]
    split = json.loads((DATASET / "splits.json").read_text(encoding="utf-8"))
    if split["test"] != [row["file_path"] for row in tests]:
        raise ValueError("Clip selection changed. Rebuild the dataset and retrain.")
    results = []
    for row in tests:
        path = processed_path(row)
        count, probs = predict(model, path)
        results.append((path.stem, row["action"], count, probs))
    save_results(RESULTS, results)


if __name__ == "__main__":
    main()

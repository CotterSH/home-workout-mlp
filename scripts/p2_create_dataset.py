"""Split whole videos before creating 30-frame windows, as in the course example."""
import json

import numpy as np

from utils.clips import CLASSES, DATA, clips, processed_path

LENGTH, STRIDE = 30, 15
DATASET = DATA / "dataset"


def windows(motion):
    if motion.ndim != 3 or motion.shape[1:] != (33, 3) or not np.isfinite(motion).all():
        raise ValueError("Expected finite 3D coordinates for all 33 landmarks")
    if len(motion) < LENGTH:
        return np.empty((0, LENGTH, 99), dtype=np.float32)
    return np.stack([motion[i:i + LENGTH].reshape(LENGTH, 99)
                     for i in range(0, len(motion) - LENGTH + 1, STRIDE)]).astype(np.float32)


def build_dataset():
    from utils.clips import folds
    rows = clips()
    DATASET.mkdir(exist_ok=True)
    parts = [{"train": [r["name"] for r in tr], "val": [r["name"] for r in va]}
             for tr, va in folds(rows)]
    for file, values in [("labels", {k:i for i,k in enumerate(CLASSES)}), ("folds", parts)]:
        (DATASET / f"{file}.json").write_text(json.dumps(values, indent=2)+"\n", encoding="utf-8")
    for r in rows:
        if r["split"] == "dev":
            x = np.load(processed_path(r))
            if not len(windows(x)):
                raise ValueError(f"No complete window for {r['name']}")
    print("Five splits of 24 train and 6 validation videos")


if __name__ == "__main__":
    build_dataset()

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
    rows = clips()
    rng = np.random.default_rng(42)
    split = {"train": [], "val": [], "test": []}
    for action in sorted(CLASSES):
        group = sorted((r for r in rows if r["action"] == action and r["split"] == "train"),
                       key=lambda r: r["file_path"])
        rng.shuffle(group)
        split["val"].append(group[0])
        split["train"].extend(group[1:])
    split["test"] = [r for r in rows if r["split"] == "test"]
    DATASET.mkdir(exist_ok=True)
    labels = {name: i for i, name in enumerate(CLASSES)}
    for part in ("train", "val"):
        xs, ys = [], []
        for row in split[part]:
            path = processed_path(row)
            batch = windows(np.load(path))
            if not len(batch):
                raise ValueError(f"Too few usable frames for {path.name}")
            xs.append(batch)
            ys.extend([labels[row["action"]]] * len(batch))
        np.save(DATASET / f"X_{part}.npy", np.concatenate(xs))
        np.save(DATASET / f"y_{part}.npy", np.array(ys, dtype=np.int64))
        print(part, len(xs), "videos,", len(ys), "windows")
    names = {key: [r["file_path"] for r in batch] for key, batch in split.items()}
    for name, obj in [("labels", labels), ("splits", names)]:
        (DATASET / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    build_dataset()

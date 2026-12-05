"""Compare the course MLP with a four-feature, nearest-centroid classifier."""
import csv
import json

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts.focus import AUDIT, CASE
from scripts.p1_2_post_processing import process
from scripts.p2_create_dataset import DATASET, windows
from scripts.p3_train_mlp import ActionMLP, RESULTS
from utils.clips import CLASSES, clips, raw_path

SEEDS = (7, 42, 2026)
FEATURES = ("knee_range_deg", "elbow_range_deg", "ankle_range_torso", "trunk_tilt_deg")


def folds(rows):
    """One source per exercise per fold. The official test clips never enter a fold."""
    rng = np.random.default_rng(42)
    groups = []
    for action in CLASSES:
        pool = sorted((r for r in rows if r["split"] == "train" and r["action"] == action),
                      key=lambda r: r["file_path"])
        rng.shuffle(pool)
        groups.append(pool)
    for i in range(5):
        yield ([r for group in groups for j, r in enumerate(group) if i != j],
               [group[i] for group in groups])


def norm(v):
    return np.linalg.norm(v, axis=-1)


def angle(a, b, c):
    u, v = a - b, c - b
    cosine = (u * v).sum(axis=-1) / np.maximum(norm(u) * norm(v), 1e-8)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def features(x):
    """Three robust ranges and one median. Both sides contribute symmetrically."""
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected nonempty, finite pose data")
    shoulders = x[:, 11:13].mean(axis=1)
    hips = x[:, 23:25].mean(axis=1)
    length = norm(shoulders - hips)
    if np.median(length) <= 1e-6:
        raise ValueError("Cannot scale a pose without a torso")
    tilt = angle(shoulders, hips, hips + [0, 1, 0])
    gap = norm(x[:, 27] - x[:, 28]) / np.maximum(length, 1e-6)
    knee = angle(x[:, 23:25], x[:, 25:27], x[:, 27:29]).mean(axis=1)
    elbow = angle(x[:, 11:13], x[:, 13:15], x[:, 15:17]).mean(axis=1)
    low, high = np.percentile([knee, elbow, gap], [10, 90], axis=1)
    return np.r_[high - low, np.median(tilt)]


def distances(x, y, query):
    """Training-only standardization. Equal weight for each training video."""
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1
    means = np.stack([x[y == k].mean(axis=0) for k in range(len(CLASSES))])
    # The common centering term cancels when subtracting the two z-scores.
    return norm((query[:, None, :] - means[None, :, :]) / scale)


def mlp_votes(train, labels, validation, seed):
    """Fixed budget to avoid selecting epochs on the fold being scored."""
    torch.manual_seed(seed)
    model = ActionMLP()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    x = torch.from_numpy(np.concatenate(train))
    y = torch.from_numpy(np.repeat(labels, [len(b) for b in train]))
    loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True)
    for _ in range(30):
        for batch, targets in loader:
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(batch), targets)
            loss.backward()
            opt.step()
    model.eval()
    with torch.inference_mode():
        return [int(model(torch.from_numpy(v)).softmax(1).mean(0).argmax()) for v in validation]


def load(path):
    with np.load(path) as archive:
        return process(archive["xyz"])


def write(name, fields, records):
    with (RESULTS / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(records)


def main():
    torch.set_num_threads(1)
    RESULTS.mkdir(exist_ok=True)
    rows = clips()
    dev = [r for r in rows if r["split"] == "train"]
    poses = {r["file_path"]: load(raw_path(r)) for r in dev}
    desc = {k: features(v) for k, v in poses.items()}
    batches = {k: windows(v) for k, v in poses.items()}
    def pack(group, source):
        return [source[r["file_path"]] for r in group]
    def labels(group):
        return np.array([CLASSES.index(r["action"]) for r in group])
    def matrix(group):
        return np.stack(pack(group, desc))

    cv = []
    for fold, (train, val) in enumerate(folds(rows), 1):
        y = labels(train)
        nearest = distances(matrix(train), y, matrix(val)).argmin(axis=1)
        votes = [mlp_votes(pack(train, batches), y, pack(val, batches), seed) for seed in SEEDS]
        for r, pred, *mlps in zip(val, nearest, *votes):
            cv.append([fold, raw_path(r).stem, r["action"], CLASSES[pred],
                       *(CLASSES[k] for k in mlps)])
    names = ["centroid", *(f"mlp_seed_{s}" for s in SEEDS)]
    write("cross_validation.csv", ["fold", "video", "actual", *names], cv)
    for i, name in enumerate(names, 3):
        print(name, sum(r[i] == r[2] for r in cv), "/", len(cv))

    # The final feature classifier uses all 15 development clips, as planned.
    # These are exploratory comparisons after the baseline test was inspected.
    tests = [r for r in rows if r["split"] == "test"]
    for r in tests:
        desc[r["file_path"]] = features(load(raw_path(r)))
    write("motion_features.csv", ["split", "video", *FEATURES],
          [[r["split"], raw_path(r).stem, *desc[r["file_path"]]] for r in rows])
    queries = [(raw_path(r).stem, r["action"], desc[r["file_path"]]) for r in tests]
    queries.append((CASE + "_focus", "JumpingJack", features(load(AUDIT / f"{CASE}.npz"))))
    scores = distances(matrix(dev), labels(dev), np.stack([q[2] for q in queries]))
    report = [[video, actual, CLASSES[d.argmin()], *f, *d]
              for (video, actual, f), d in zip(queries, scores)]
    write("feature_predictions.csv", ["video", "actual", "predicted", *FEATURES,
                                     *(f"distance_{k}" for k in CLASSES)], report)
    split = json.loads((DATASET / "splits.json").read_text(encoding="utf-8"))
    matched = [r for r in dev if r["file_path"] in split["train"]]
    if len(matched) != 12 or set(split["train"]) & set(split["test"]):
        raise ValueError("Invalid baseline split")
    same_n = distances(matrix(matched), labels(matched), matrix(tests))
    with (RESULTS / "test_predictions.csv").open(encoding="utf-8") as f:
        baseline = {r["video"]: r["predicted"] for r in csv.DictReader(f)}
    paired = [[video, actual, baseline[video], CLASSES[d.argmin()], predicted]
              for (video, actual, predicted, *_), d in zip(report[:-1], same_n, strict=True)]
    write("matched_comparison.csv", ["video", "actual", "mlp_12", "centroid_12", "centroid_15"], paired)
    print("Matched 12-clip centroids:", sum(r[1] == r[3] for r in paired), "/", len(tests))
    print("Original clips:", sum(r[1] == r[2] for r in report[:-1]), "/", len(tests))
    print("Separate follow-up:", report[-1][2])


if __name__ == "__main__":
    main()

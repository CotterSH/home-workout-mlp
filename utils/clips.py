"""Video identities and paths shared by every stage."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CLASSES = ("BodyWeightSquats", "PushUps", "JumpingJack")
RAW = {"train": "raw_keypoints", "test": "test_keypoints"}


def clips():
    with (DATA / "clips.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    seen = set()
    counts = Counter()
    for row in rows:
        action, group, part = row["action"], row["source_group"], row["split"]
        path = Path(row["file_path"])
        if action not in CLASSES or part not in RAW or path.parts != (part, action, path.name):
            raise ValueError(f"Invalid clip path: {path}")
        if not path.name.startswith(f"v_{action}_{group}_c") or (action, group) in seen:
            raise ValueError(f"Incorrect or repeated UCF101 source group: {path}")
        seen.add((action, group))
        counts[part, action] += 1
    expected = {(s, c): n for s, n in (("train", 5), ("test", 2)) for c in CLASSES}
    if counts != expected or len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Expected 15 distinct development clips and 6 distinct test clips")
    return rows


def raw_path(row):
    return DATA / RAW[row["split"]] / row["action"] / Path(row["file_path"]).with_suffix(".npz").name


def processed_path(row):
    return DATA / "processed" / row["split"] / row["action"] / raw_path(row).with_suffix(".npy").name

"""Extract hip-relative world coordinates. Use a fresh tracker per video."""
import argparse
import hashlib
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from utils.clips import clips, raw_path


def extract(path, frames=None, threshold=0.5, keep=1.0):
    poses = []
    video = cv2.VideoCapture(str(path))
    try:
        with mp.solutions.pose.Pose(model_complexity=2, smooth_landmarks=True,
                                    min_detection_confidence=threshold,
                                    min_tracking_confidence=0.5) as pose:
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                if keep < 1:
                    frame = frame[:round(frame.shape[0] * keep)]
                result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if result.pose_world_landmarks:
                    poses.append([(p.x, -p.y, p.z) for p in result.pose_world_landmarks.landmark])
                else:
                    poses.append(np.full((33, 3), np.nan))
    finally:
        video.release()
    if not poses or (frames is not None and len(poses) != frames):
        raise ValueError(f"Unexpected number of frames in {path.name}: {len(poses)}")
    return np.asarray(poses, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_directory", type=Path, help="Folder containing train/ and test/")
    directory = parser.parse_args().video_directory
    for row in clips():
        source = directory / row["file_path"]
        if hashlib.sha256(source.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Video differs from the manifest: {source.name}")
        xyz = extract(source, int(row["frames"]))
        if row["split"] == "dev" and not np.isfinite(xyz).any():
            xyz = extract(source, int(row["frames"]), threshold=0.3)
        dest = raw_path(row)
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest, xyz=xyz)
        print(source.name, np.isfinite(xyz[:, 0, 0]).sum(), "/", len(xyz), flush=True)


if __name__ == "__main__":
    main()

"""Apply the Assignment 3 pipeline independently to each clip."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from utils.clips import clips, processed_path, raw_path


def height_correction(xyz):
    """Use the lower of the two foot tips (31, 32) as ground, as in class."""
    out = xyz.copy()
    floor = np.minimum(out[:, 31, 1], out[:, 32, 1])
    out[:, :, 1] = np.maximum(out[:, :, 1] - floor[:, None], 0)
    return out


def process(xyz):
    if xyz.ndim != 3 or xyz.shape[1:] != (33, 3):
        raise ValueError(f"Expected (frames, 33, 3), got {xyz.shape}")
    good = np.isfinite(xyz).all(axis=(1, 2))
    if not good.any():
        return np.empty((0, 33, 3), dtype=np.float32)
    filled = xyz.copy()
    if not good.all():
        # Interpolate missing frames, holding the first/last pose at the edges.
        index = np.arange(len(xyz))
        for joint in range(33):
            for axis in range(3):
                filled[:, joint, axis] = np.interp(index, index[good], xyz[good, joint, axis])
    smooth = gaussian_filter1d(height_correction(filled), sigma=1, axis=0, mode="nearest")
    return height_correction(smooth)


def main():
    for row in clips():
        with np.load(raw_path(row)) as data:
            xyz = data["xyz"]
        if len(xyz) != int(row["frames"]):
            raise ValueError(f"Wrong frame count in {raw_path(row)}")
        target = processed_path(row)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, process(xyz))
        print(target.stem, "missing frames:", (~np.isfinite(xyz).all(axis=(1, 2))).sum())


if __name__ == "__main__":
    main()

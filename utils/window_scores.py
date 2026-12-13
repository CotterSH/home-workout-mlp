"""Window-level scores for an offline replay. Whole-video decisions stay unchanged."""
import numpy as np
import torch
from scripts.p2_create_dataset import LENGTH, STRIDE
from utils.model import design


@torch.inference_mode()
def window_scores(model, motion, variant):
    batches = design(motion, variant)
    if not len(batches):
        return np.empty((0,3), dtype=np.float32)
    return model(torch.from_numpy(batches)).softmax(1).numpy()


def nearest(pos, count):
    """Closest window center among those covering pos. Return None for unused tail."""
    if count == 0 or pos < 0 or pos >= (count-1)*STRIDE + LENGTH:
        return None
    return min(count-1, max(0, (2*pos - LENGTH + 1 + STRIDE) // (2*STRIDE)))

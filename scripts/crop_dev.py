"""Generate paired, lower-frame cropped views ONLY for development videos."""
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import numpy as np
from utils.clips import DATA, clips


def path_for(row, keep=.65):
    if row['split'] != 'dev':
        raise ValueError('Development videos only')
    if keep not in (.65,.8):
        raise ValueError('Unexpected crop')
    return DATA / ('dev_crop' if keep == .65 else 'dev_mild') / (row['name'] + '.npz')


def make(root, row, keep):
    from scripts.p1_create_raw_keypoints import extract
    path = root / row['file_path']
    if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
        raise ValueError(path)
    target = path_for(row, keep)
    target.parent.mkdir(exist_ok=True)
    # Match the detection threshold used for each corresponding original.
    t = .3 if row['name'] == 'v_JumpingJack_g13_c01' else .5
    xyz = extract(path, int(row['frames']), threshold=t, keep=keep)
    np.savez_compressed(target, xyz=xyz)
    print(row['name'], np.isfinite(xyz).all((1,2)).sum(), len(xyz), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--keep', type=float, choices=(.65, .8), default=.65)
    args = p.parse_args()
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda r: make(args.root, r, args.keep), [r for r in clips() if r['split']=='dev']))

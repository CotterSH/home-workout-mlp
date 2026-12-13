"""Optional re-extraction from local original UCF101 files, verification by SHA-256."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path
import numpy as np
from utils.clips import DATA, clips, CLASSES

ROOT = DATA / 'reserve'


def manifest():
    with (ROOT/'clips.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    all_rows = clips()+rows
    if len(rows)!=24 or any(sum(r['action']==c for r in rows)!=8 for c in CLASSES):
        raise ValueError('Expected 8 clips per action')
    if len({(r['action'],r['group']) for r in all_rows})!=len(all_rows):
        raise ValueError('Group overlap')
    if len({r['sha256'] for r in all_rows})!=len(all_rows):
        raise ValueError('File overlap')
    for r in rows:
        if r['name']!=f"v_{r['action']}_{r['group']}_c01":
            raise ValueError(r)
    return rows


def make(root, r):
    from scripts.p1_create_raw_keypoints import extract
    p = root/r['file_path']
    if hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']:
        raise ValueError(p)
    for name,keep in [('full',1.),('crop',.65)]:
        d = ROOT/name
        d.mkdir(parents=True, exist_ok=True)
        xyz = extract(p, int(r['frames']), keep=keep)
        np.savez_compressed(d/(r['name']+'.npz'),xyz=xyz)
        print(r['name'],name,len(xyz),int(np.isfinite(xyz).all((1,2)).sum()),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--workers',type=int,default=1)
    args = p.parse_args()
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda r:make(args.root,r),manifest()))

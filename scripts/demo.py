"""Predict a single clip, or evaluate an independent recording session."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from scripts.p4_predict import evaluate, selected, score
from utils.model import load_model
from utils.clips import CLASSES, clips

SUFFIXES={'.mp4','.mov','.avi','.m4v','.mkv'}

def read(path):
    if path.suffix.lower()=='.npz':
        with np.load(path,allow_pickle=False) as z:
            return z['xyz']
    from scripts.p1_create_raw_keypoints import extract
    return extract(path)

def classify(path):
    torch.set_num_threads(1)
    variant=selected()
    return score(read(path),load_model(variant),variant)

def personal(directory,out):
    seen={r['sha256'] for r in clips()}
    records=[]
    sources={}
    for action in CLASSES:
        folder=directory/action
        videos=sorted(p for p in folder.glob('*') if p.suffix.lower() in SUFFIXES)
        if not videos:
            raise ValueError(f'No video under {folder}')
        for i,path in enumerate(videos,1):
            with path.open('rb') as stream:
                digest=hashlib.file_digest(stream,'sha256').hexdigest()
            if digest in seen:
                raise ValueError(f'Duplicate or previously used clip: {path.name}')
            seen.add(digest)
            name=f'{action}_{i:02}'
            keypoints=out/'poses'/(name+'.npz')
            keypoints.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(keypoints,xyz=read(path))
            records.append((name,action,keypoints))
            sources[name]=path
    evaluate(records,out)
    return sources

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--out',type=Path,default=Path('personal'))
    parser.add_argument('--mp4',type=Path)
    args=parser.parse_args()
    if args.input.is_file():
        if args.mp4:parser.error('--mp4 requires a folder with one subfolder per class')
        print(classify(args.input))
    elif args.input.is_dir():
        sources=personal(args.input,args.out)
        if args.mp4:
            from scripts.render_motion import render
            poses={name:args.out/'poses'/(name+'.npz') for name in sources}
            render(sources,poses,args.out/'predictions.csv',args.mp4,False)
    else:
        parser.error('Input does not exist')

if __name__=='__main__':
    main()

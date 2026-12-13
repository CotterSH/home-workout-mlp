"""Re-evaluate lower-frame cropping without fitting or counting derivative videos."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from scripts.p4_predict import selected,score
from utils.clips import clips,DATA,RESULTS,save_rows,raw_path
from utils.model import load_model

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',nargs='?',type=Path,help='Optional original video root to refresh cropped poses')
    args=p.parse_args()
    torch.set_num_threads(1)
    v=selected()
    model=load_model(v)
    rows=[]
    for r in clips():
        if r['split']!='test' or r['action']!='JumpingJack':continue
        cropped=DATA/'crop'/(r['name']+'.npz')
        if args.root:
            from scripts.p1_create_raw_keypoints import extract
            path=args.root/r['file_path']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=r['sha256']:raise ValueError(path)
            xyz=extract(path,int(r['frames']),keep=.65)
            cropped.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(cropped,xyz=xyz)
        for keep,file in [(1.,raw_path(r)),(.65,cropped)]:
            with np.load(file) as z:
                xyz=z['xyz']
            entry=score(xyz,model,v)
            rows.append(dict(video=r['name'],keep=keep,detected=int(np.isfinite(xyz).all((1,2)).sum()),**entry))
            print(r['name'],keep,entry['predicted'],entry['JumpingJack'],flush=True)
    save_rows(RESULTS/'crop_check.csv',rows)

if __name__=='__main__':
    main()

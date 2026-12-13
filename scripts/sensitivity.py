"""Paired diagnostics on held-out development folds only. No checkpoint changes."""
from collections import defaultdict
import csv
import numpy as np
import torch
from scripts.p3_train_mlp import fit,SEEDS
from utils.clips import CLASSES,RESULTS,clips,folds,processed_path,save_rows
from utils.model import design,predict

def yaw(x,degrees):
    """Rotate already estimated coordinates, with no new visibility or occlusion."""
    a=np.deg2rad(degrees)
    c,s=np.cos(a),np.sin(a)
    return x @ np.array([[c,0,-s],[0,1,0],[s,0,c]],dtype=x.dtype)

def variants(x,model):
    full=design(x,model)
    return dict(whole=full, first=full[:1],last=full[-1:],
                yaw45=design(yaw(x,45),model),yaw_minus45=design(yaw(x,-45),model))

def main():
    torch.set_num_threads(1)
    dev=[r for r in clips() if r['split']=='dev']
    with (RESULTS/'cv_predictions.csv').open() as f:
        reference={(r['variant'],int(r['seed']),r['video']):r for r in csv.DictReader(f)}
    details=[]
    groups=defaultdict(list)
    for key in ('xyz','joint4'):
        samples={r['name']:variants(np.load(processed_path(r)),key) for r in dev}
        train_inputs={name:v['whole'] for name,v in samples.items()}
        for seed in SEEDS:
            for fold,(train,val) in enumerate(folds(dev),1):
                model=fit(train,train_inputs,key,seed)
                for r in val:
                    name=r['name']
                    ref=reference[key,seed,name]
                    truth=r['action']
                    for condition,x in samples[name].items():
                        probs=predict(model,x)
                        predicted=CLASSES[probs.argmax()]
                        if condition=='whole':
                            np.testing.assert_allclose(probs,[float(ref[c]) for c in CLASSES],atol=1e-5)
                        item=dict(model=key,seed=seed,fold=fold,video=name,condition=condition,
                            actual=truth,predicted=predicted,reference=ref['predicted'],
                            p_true=round(float(probs[CLASSES.index(truth)]),7),windows=len(x))
                        details.append(item)
                        groups[key,condition].append(item)
    summary=[]
    for (key,condition),rows in groups.items():
        ok=[r['actual']==r['predicted'] for r in rows]
        orig=[r['actual']==r['reference'] for r in rows]
        entry=dict(model=key,condition=condition,n=len(rows),hits=sum(ok),
            flips=sum(r['predicted']!=r['reference'] for r in rows),
            lost=sum(b and not a for a,b in zip(ok,orig)),
            gained=sum(a and not b for a,b in zip(ok,orig)),
            mean_true_prob=round(float(np.mean([r['p_true'] for r in rows])),6))
        summary.append(entry)
        print(entry,flush=True)
    save_rows(RESULTS/'sensitivity.csv',summary)
    save_rows(RESULTS/'sensitivity_paired.csv',details)

if __name__=='__main__':
    main()

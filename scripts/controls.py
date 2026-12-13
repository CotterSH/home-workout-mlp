"""Post-selection checks. Use development videos only and never change checkpoints."""
import csv
import numpy as np
import torch
from scripts.p3_train_mlp import SEEDS, fit
from utils.clips import CLASSES, RESULTS, clips, folds, processed_path, save_rows
from utils.model import design, predict

FEATURES = ('knee', 'elbow', 'ankle_gap', 'tilt')


def resample(x, source, target):
    """Linearly interpolate the pose timeline without extrapolating either end."""
    if source == target:
        return x.copy()
    end = int(np.floor((len(x)-1)*target/source))
    t = np.arange(end+1)*source/target
    i = np.floor(t).astype(int)
    w = (t-i)[:,None,None]
    return ((1-w)*x[i]+w*x[np.minimum(i+1,len(x)-1)]).astype(np.float32)


def drop(x, index):
    copy = x.copy()
    copy[:, index] = 0
    return copy


def main():
    torch.set_num_threads(1)
    dev = [r for r in clips() if r['split']=='dev']
    with (RESULTS/'cv_predictions.csv').open() as f:
        reference = {(int(r['seed']),r['video']):r for r in csv.DictReader(f)
                     if r['variant']=='joint4'}
    conditions = {'native':{}, 'fps25':{}, 'fps30':{}, **{'no_'+k:{} for k in FEATURES}}
    for r in dev:
        key = r['name']
        x = np.load(processed_path(r))
        values = design(x,'joint4')
        conditions['native'][key] = values
        for rate in (25,30):
            conditions['fps'+str(rate)][key] = design(resample(x,float(r['fps']),rate),'joint4')
        for i,feature in enumerate(FEATURES):
            conditions['no_'+feature][key] = drop(values,i)
    summary, details = [], []
    for name, batches in conditions.items():
        if any(len(x)==0 for x in batches.values()):
            raise ValueError('No complete window in '+name)
        records=[]
        for seed in SEEDS:
            for fold,(tr,va) in enumerate(folds(dev),1):
                model = fit(tr,batches,'joint4',seed)
                for r in va:
                    key = r['name']
                    q = predict(model,batches[key])
                    pred = CLASSES[q.argmax()]
                    ref = reference[seed,key]
                    if name=='native':
                        np.testing.assert_allclose(q,[float(ref[c]) for c in CLASSES],atol=1e-5)
                    records.append(dict(condition=name,seed=seed,fold=fold,video=key,
                        actual=r['action'],predicted=pred,original=ref['predicted'],
                        **{k:round(float(v),7) for k,v in zip(CLASSES,q)}))
        details.extend(records)
        correct = lambda r: r['actual']==r['predicted']
        entry=dict(condition=name,windows=sum(map(len,batches.values())),hits=sum(map(correct,records)),
                   n=len(records),**{k:sum(correct(r) for r in records if r['actual']==k) for k in CLASSES},
                   **{'seed_'+str(s):sum(correct(r) for r in records if r['seed']==s) for s in SEEDS},
                   flips=sum(r['original']!=r['predicted'] for r in records))
        summary.append(entry)
        print(entry,flush=True)
    save_rows(RESULTS/'controls.csv',summary)
    save_rows(RESULTS/'control_predictions.csv',details)


if __name__=='__main__':
    main()

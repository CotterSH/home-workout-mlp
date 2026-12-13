"""Exploratory paired study on development folds. No test data or checkpoint writes."""
import csv
from collections import Counter
import numpy as np
import torch
from scripts.crop_dev import path_for
from scripts.p1_2_post_processing import process
from scripts.p2_create_dataset import LENGTH, STRIDE
from scripts.p3_train_mlp import SEEDS, fit
from utils.clips import CLASSES, RESULTS, clips, folds, processed_path, save_rows
from utils.model import design, predict, norm

VIEWS = ('full', 'mild', 'crop')
FEATURES = ('control', 'cross', 'span')
OUT = RESULTS / 'wrist'


def relative_height(motion):
    shoulder = motion[:, 11:13].mean(1)
    torso = norm(shoulder - motion[:, 23:25].mean(1))
    y = motion[:, 15:17, 1].mean(1) - shoulder[:, 1]
    return y / np.maximum(torso, 1e-6)


def crossings(y):
    # A shoulder-level dead band avoids counting small fluctuations as swings.
    side = np.sign(y[np.abs(y) > .10])
    return int(np.count_nonzero(np.diff(side)))


def extra(y):
    if len(y) < LENGTH:
        return np.empty((0, 2), np.float32)
    blocks = np.lib.stride_tricks.sliding_window_view(y, LENGTH)[::STRIDE]
    span = np.diff(np.percentile(blocks,[10,90],axis=1),axis=0)[0]
    return np.column_stack(([crossings(b) for b in blocks],span)).astype(np.float32)


def inputs(row, view):
    if row['split'] != 'dev' or view not in VIEWS:
        raise ValueError('Expected one development clip')
    if view == 'full':
        motion = np.load(processed_path(row), allow_pickle=False)
    else:
        with np.load(path_for(row, .8 if view == 'mild' else .65), allow_pickle=False) as a:
            motion = process(a['xyz'])
    base = design(motion, 'joint4')
    if not len(base):
        raise ValueError('No usable windows in '+row['name'])
    y = relative_height(motion)
    wrist = extra(y)
    # Keep four original inputs. Add one scalar with the same fixed divisor in both probes.
    extras = (np.zeros(len(base)), wrist[:,0]/2, wrist[:,1]/2)
    return {k:np.column_stack([base,x]).astype(np.float32) for k,x in zip(FEATURES,extras)}, y, wrist


def analyze(dev):
    raw, signals, windows = {}, [], []
    for row in dev:
        n = row['name']
        for view in VIEWS:
            raw[n,view], y, w = inputs(row,view)
            for i,h in enumerate(y):
                signals.append(dict(video=n,view=view,frame=i+1,wrist_height=round(float(h),6)))
            for i,(c,s) in enumerate(w):
                windows.append(dict(video=n,view=view,first=i*STRIDE+1,last=i*STRIDE+LENGTH,
                                    crossings=int(c),span=round(float(s),6)))
    save_rows(OUT/'height.csv',signals)
    save_rows(OUT/'windows.csv',windows)
    return raw


def main():
    torch.set_num_threads(1)
    dev = [r for r in clips() if r['split']=='dev']
    raw = analyze(dev)
    with (RESULTS/'robustness_predictions.csv').open() as f:
        previous = {(r['training'],int(r['seed']),r['video'],r['view']):r for r in csv.DictReader(f)}
    records, stats = [], []
    for train in ('original','augment'):
        refs = {}
        for feature in FEATURES:
            batches = {}
            for r in dev:
                n = r['name']
                data = raw[n,'full'][feature]
                if train=='augment':
                    data = np.concatenate([data,raw[n,'crop'][feature]])
                batches[n] = data
            rows = []
            for seed in SEEDS:
                for fold,(tr,va) in enumerate(folds(dev),1):
                    model = fit(tr,batches,'joint4',seed,extra_input=True)
                    for r in va:
                        n, label = r['name'], r['action']
                        for view in VIEWS:
                            q = predict(model,raw[n,view][feature])
                            masked = predict(model,raw[n,view]['control'])
                            pred = CLASSES[q.argmax()]
                            key = seed,n,view
                            if feature=='control':
                                ref = previous[train,seed,n,view]
                                if pred != ref['predicted']:
                                    raise AssertionError('Fifth-column control changed predictions')
                                refs[key] = pred
                            base = refs[key]
                            change = ('fixed' if pred==label else 'lost') if (base==label)!=(pred==label) else 'same'
                            rows.append(dict(training=train,feature=feature,view=view,seed=seed,fold=fold,
                                video=n,actual=label,control=base,predicted=pred,change=change,
                                masked=CLASSES[masked.argmax()],masked_true=round(float(masked[CLASSES.index(label)]),7),
                                **{c:round(float(v),7) for c,v in zip(CLASSES,q)}))
            records.extend(rows)
            for view in VIEWS:
                part = [r for r in rows if r['view']==view]
                counts = Counter(r['change'] for r in part)
                wrong = [r for r in part if r['actual']!=r['predicted']]
                stats.append(dict(training=train,feature=feature,view=view,n=len(part),errors=len(wrong),
                    error_videos=len({r['video'] for r in wrong}),fixed=counts['fixed'],lost=counts['lost'],
                    masked_errors=sum(r['masked']!=r['actual'] for r in part),
                    nll=round(float(np.mean([-np.log(max(r[r['actual']],1e-7)) for r in part])),5),
                    **{c:sum(r['actual']==c for r in wrong) for c in CLASSES},
                    **{f'seed_{s}':sum(r['seed']==s for r in wrong) for s in SEEDS}))
    save_rows(OUT/'predictions.csv',records)
    save_rows(OUT/'summary.csv',stats)


if __name__=='__main__':
    main()

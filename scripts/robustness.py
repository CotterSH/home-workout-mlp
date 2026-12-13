"""Post-selection experiment. Never overwrites weights or reads a test clip."""
import csv
import numpy as np
import torch
from scripts.crop_dev import path_for
from scripts.p1_2_post_processing import process
from scripts.p3_train_mlp import SEEDS, fit
from utils.clips import CLASSES, RESULTS, clips, folds, processed_path, save_rows
from utils.model import design, predict


def views(row):
    name = row['name']
    path = path_for(row)
    with np.load(path, allow_pickle=False) as data:
        xyz = data['xyz']
    if xyz.shape != (int(row['frames']), 33, 3):
        raise ValueError(name)
    original = design(np.load(processed_path(row)), 'joint4')
    cropped = design(process(xyz), 'joint4')
    if len(cropped) not in (0, len(original)):
        raise ValueError(name)
    return original, cropped, int(np.isfinite(xyz).all((1,2)).sum())


def train_data(original, crop):
    # Equal number and order of labels for repeat and augment, including fallback.
    return {'original': original, 'repeat': np.concatenate([original, original]),
            'augment': np.concatenate([original, crop if len(crop) else original])}


def compare(rows, reference, condition, view):
    hits = lambda r: r['actual'] == r['predicted']
    paired = [(hits(reference[r['seed'],r['video']]),hits(r)) for r in rows]
    return dict(training=condition, view=view, n=len(rows), hits=sum(map(hits, rows)),
                fixed=sum(not before and after for before,after in paired),
                lost=sum(before and not after for before,after in paired),
                changed_videos=len({r['video'] for r,(b,a) in zip(rows,paired) if b!=a}),
                missing=sum(r['predicted']=='Unclassified' for r in rows),
                **{c:sum(hits(r) for r in rows if r['actual']==c) for c in CLASSES},
                **{'seed_'+str(s):sum(hits(r) for r in rows if r['seed']==s) for s in SEEDS})


def main():
    torch.set_num_threads(1)
    dev = [r for r in clips() if r['split']=='dev']
    with (RESULTS/'cv_predictions.csv').open() as f:
        previous = {(int(r['seed']),r['video']):r for r in csv.DictReader(f)
                    if r['variant']=='joint4'}
    test = {'full':{}, 'crop':{}, 'mild':{}}
    train = {'original':{}, 'repeat':{}, 'augment':{}}
    quality, features = [], []
    for r in dev:
        n = r['name']
        a,b,tracked = views(r)
        test['full'][n], test['crop'][n] = a,b
        with np.load(path_for(r, .8), allow_pickle=False) as d:
            mild = d['xyz']
        if mild.shape != (int(r['frames']), 33, 3):
            raise ValueError(n)
        test['mild'][n] = design(process(mild),'joint4')
        for view in test:
            x = test[view][n]
            f = np.mean(x,axis=0)*[180,180,2,180] if len(x) else [np.nan]*4
            features.append(dict(video=n, view=view, windows=len(x),
                                 knee=round(f[0],4), elbow=round(f[1],4),
                                 ankle_gap=round(f[2],4), tilt=round(f[3],4)))
        quality.append(dict(video=n,fold=r['fold'],frames=r['frames'],tracked=tracked,
                            mild_tracked=int(np.isfinite(mild).all((1,2)).sum()),
                            crop_windows=len(b),repeat_instead=int(not len(b))))
        for key,values in train_data(a,b).items():
            train[key][n] = values
    records, summary, baseline = [], [], {}
    for key,batches in train.items():
        pairs = {v:[] for v in test}
        for seed in SEEDS:
            for fold,(tr,va) in enumerate(folds(dev),1):
                model = fit(tr,batches,'joint4',seed)
                for r in va:
                    n = r['name']
                    for view,inputs in test.items():
                        q = predict(model,inputs[n])
                        label = 'Unclassified' if q is None else CLASSES[q.argmax()]
                        if key=='original' and view=='full':
                            ref = previous[seed,n]
                            np.testing.assert_allclose(q,[float(ref[c]) for c in CLASSES],atol=1e-5)
                        entry = dict(training=key,view=view,seed=seed,fold=fold,video=n,
                                     actual=r['action'],predicted=label,
                                     **{c:round(float(q[i]),7) if q is not None else ''
                                        for i,c in enumerate(CLASSES)})
                        pairs[view].append(entry)
        for view,rows in pairs.items():
            if key=='original':
                baseline[view] = {(r['seed'],r['video']):r for r in rows}
            stats = compare(rows,baseline[view],key,view)
            records.extend(rows)
            summary.append(stats)
            print(stats,flush=True)
    save_rows(RESULTS/'crop_quality.csv',quality)
    save_rows(RESULTS/'robustness_features.csv',features)
    save_rows(RESULTS/'robustness_predictions.csv',records)
    save_rows(RESULTS/'robustness.csv',summary)


if __name__=='__main__':
    main()

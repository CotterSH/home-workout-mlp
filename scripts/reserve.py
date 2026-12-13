"""One locked audit with the unused UCF101 train01 groups. No model selected here."""
import csv
import numpy as np
import torch
from scripts.wrist import OUT, FEATURES, VIEWS, extra, inputs, relative_height
from scripts.p3_train_mlp import fit
from scripts.p1_2_post_processing import process
from scripts.reserve_poses import ROOT, manifest
from utils.clips import clips, CLASSES, save_rows
from utils.model import design, predict, load_model


def choose(has_signal, control, cross):
    return cross if has_signal else control


def follow_up():
    with (OUT/'windows.csv').open() as f:
        signal = {(x['video'],x['view']) for x in csv.DictReader(f) if int(x['crossings'])}
    with (OUT/'predictions.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['training']=='augment']
    scores = {(r['seed'],r['video'],r['view'],r['feature']):r for r in rows}
    results = []
    for (seed,n,v,k),r in scores.items():
        if k!='control':
            continue
        cross = scores[seed,n,v,'cross']
        chosen = choose((n,v) in signal,r,cross)
        results.append(dict(seed=seed,video=n,view=v,actual=r['actual'],control=r['predicted'],
                            cross=cross['predicted'],used=chosen['feature'],predicted=chosen['predicted']))
    save_rows(OUT/'switch_dev.csv',results)
    for view in VIEWS:
        part = [r for r in results if r['view']==view]
        print('dev',view,len(part),sum(r['actual']!=r['predicted'] for r in part))


def train_models():
    dev = [r for r in clips() if r['split']=='dev']
    batches = {k:{} for k in FEATURES}
    for row in dev:
        a,b = inputs(row,'full')[0], inputs(row,'crop')[0]
        for k in FEATURES:
            batches[k][row['name']] = np.concatenate([a[k],b[k]])
    return {k:fit(dev,batches[k],'joint4',42,extra_input=True) for k in FEATURES}


def predict_clip(models, baseline, motion):
    x = design(motion,'joint4')
    counts = extra(relative_height(motion)) if len(x) else np.empty((0,2))
    active = int((counts[:,0]>0).sum())
    prob = {'original':predict(baseline,x)}
    for k,z in zip(FEATURES, (np.zeros(len(x)),counts[:,0]/2,counts[:,1]/2)):
        prob[k] = predict(models[k],np.column_stack([x,z]).astype(np.float32))
    prob['switch'] = choose(active,prob['control'],prob['cross'])
    return active,len(x),prob


def main():
    torch.set_num_threads(1)
    follow_up()
    models = train_models()
    base = load_model('joint4')
    details,summary,features = [],[],[]
    for r in manifest():
        for view in ('full','crop'):
            with np.load(ROOT/view/(r['name']+'.npz')) as z:
                raw = z['xyz']
            if raw.shape != (int(r['frames']),33,3):
                raise ValueError(r['name'])
            motion = process(raw)
            active,count,prob = predict_clip(models,base,motion)
            x = design(motion,'joint4')
            avg = x.mean(0)*[180,180,2,180] if count else [np.nan]*4
            features.append(dict(video=r['name'],view=view,active=active,windows=count,
                                 knee=round(avg[0],5),elbow=round(avg[1],5),
                                 gap=round(avg[2],5),tilt=round(avg[3],5)))
            for k,p in prob.items():
                details.append(dict(video=r['name'],view=view,actual=r['action'],model=k,
                                    detected=int(np.isfinite(raw).all((1,2)).sum()),frames=len(raw),
                                    windows=count,active=active,predicted='Unclassified' if p is None else CLASSES[p.argmax()],
                                    **{c:round(float(p[i]),7) if p is not None else '' for i,c in enumerate(CLASSES)}))
    for view in ('full','crop'):
        rows = [r for r in details if r['view']==view]
        ref = {r['video']:r['actual']==r['predicted'] for r in rows if r['model']=='control'}
        for k in ('original',*FEATURES,'switch'):
            part = [r for r in rows if r['model']==k]
            errors = [r for r in part if r['actual']!=r['predicted']]
            summary.append(dict(view=view,model=k,n=len(part),errors=len(errors),
                                fixed=sum(not ref[r['video']] and r['actual']==r['predicted'] for r in part),
                                lost=sum(ref[r['video']] for r in errors),
                                missing=sum(r['predicted']=='Unclassified' for r in part),
                                **{c:sum(r['actual']==c for r in errors) for c in CLASSES}))
    save_rows(OUT/'reserve_features.csv',features)
    save_rows(OUT/'reserve_predictions.csv',details)
    save_rows(OUT/'reserve_summary.csv',summary)


if __name__=='__main__':
    main()

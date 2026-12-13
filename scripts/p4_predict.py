"""Evaluate locked models by video, keeping the six earlier pilot clips separate."""
import json
from pathlib import Path
import numpy as np
import torch
from utils.clips import CLASSES, MODELS, RESULTS, clips, raw_path, save_rows
from utils.model import load_model, design, predict
from scripts.p1_2_post_processing import process

def selected():
    return json.loads((MODELS/'selection.json').read_text())['variant']

def score(xyz, model, variant):
    batch=design(process(xyz),variant)
    probabilities=predict(model,batch)
    if probabilities is None:
        return {'model':variant,'windows':0,'predicted':'Unclassified','score':0.,**{k:0. for k in CLASSES}}
    return {'model':variant,'windows':len(batch),'predicted':CLASSES[probabilities.argmax()],
            'score':round(float(max(probabilities)),6),
            **{k:round(float(p),6) for k,p in zip(CLASSES,probabilities)}}

def evaluate(rows,out):
    from utils.plot import plot
    torch.set_num_threads(1)
    final=selected()
    variants=list(dict.fromkeys(['xyz',final]))
    models={v:load_model(v) for v in variants}
    records=[]
    for name,action,path in rows:
        with np.load(path) as data:
            xyz=data['xyz']
        for v in variants:
            item=score(xyz,models[v],v)
            records.append(dict(video=name,actual=action,frames=len(xyz),
                         detected=int(np.isfinite(xyz).all(axis=(1,2)).sum()),**item))
    save_rows(out/'predictions.csv',records)
    for v in variants:
        group=[r for r in records if r['model']==v]
        print(out.name,v,sum(r['actual']==r['predicted'] for r in group),'/',len(group))
        print('errors',[(r['video'],r['predicted'],r['score']) for r in group if r['actual']!=r['predicted']])
    plot(records,variants,out)

def main():
    for part in ['test','pilot']:
        rows=[(r['name'],r['action'],raw_path(r)) for r in clips() if r['split']==part]
        evaluate(rows,RESULTS/part)

if __name__=='__main__':
    main()

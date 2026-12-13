"""One row per source video. The evaluation unit is always the video."""
from pathlib import Path
import csv
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
RESULTS=ROOT/'results'
MODELS=ROOT/'checkpoints'
CLASSES=('BodyWeightSquats','PushUps','JumpingJack')

def clips():
    with (DATA/'clips.csv').open(encoding='utf8') as f:
        rows=list(csv.DictReader(f))
    if len({(r['action'],r['group']) for r in rows})!=len(rows) or len({r['sha256'] for r in rows})!=len(rows):
        raise ValueError('Duplicate video or UCF101 group')
    for r in rows:
        assert r['name']==f"v_{r['action']}_{r['group']}_c01"
        assert r['action'] in CLASSES and r['split'] in ('dev','pilot','test')
        assert (r['split']=='dev') == bool(r['fold'])
    for part,n in [('dev',10),('test',5),('pilot',2)]:
        assert Counter(r['action'] for r in rows if r['split']==part)=={k:n for k in CLASSES}
    return rows

def folds(rows):
    dev=[r for r in rows if r['split']=='dev']
    for i in range(1,6):
        va=[r for r in dev if int(r['fold'])==i]
        assert Counter(r['action'] for r in va)=={k:2 for k in CLASSES}
        yield [r for r in dev if int(r['fold'])!=i],va

def raw_path(r):
    return DATA/'poses'/(r['name']+'.npz')

def processed_path(r):
    return DATA/'processed'/(r['name']+'.npy')

def save_rows(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

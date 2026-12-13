"""Select the representation on development videos, never on test or pilot data."""
import json
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from utils.clips import CLASSES, RESULTS, MODELS, clips, folds, processed_path, save_rows
from utils.model import DIMS, design, network, predict

SEEDS=(42,7,2026)
EPOCHS=30

def fit(rows, batches, variant, seed, *, extra_input=False):
    torch.manual_seed(seed)
    model=network(variant)
    if extra_input:
        # Pad only the first weight matrix. Preserve all random draws and batch order.
        if variant != 'joint4':
            raise ValueError('Wrist study expects joint4')
        layer=model[0]
        layer.weight=torch.nn.Parameter(torch.nn.functional.pad(layer.weight.detach(),(0,1)))
        layer.in_features+=1
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    x=torch.from_numpy(np.concatenate([batches[r['name']] for r in rows]))
    y=torch.tensor([CLASSES.index(r['action']) for r in rows for _ in batches[r['name']]])
    loader=DataLoader(TensorDataset(x,y),batch_size=16,shuffle=True)
    for _ in range(EPOCHS):
        for batch,labels in loader:
            optimizer.zero_grad()
            loss=torch.nn.functional.cross_entropy(model(batch),labels)
            loss.backward()
            optimizer.step()
    return model.eval()

def main():
    torch.set_num_threads(1)
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    dev=[r for r in clips() if r['split']=='dev']
    motions={r['name']:np.load(processed_path(r)) for r in dev}
    details=[]
    summary=[]
    for variant in DIMS:
        batches={name:design(x,variant) for name,x in motions.items()}
        if any(not len(x) for x in batches.values()):
            raise ValueError('A development clip cannot be represented')
        counts=[]
        losses=[]
        for seed in SEEDS:
            hits=0
            for fold,(train,val) in enumerate(folds(dev),1):
                model=fit(train,batches,variant,seed)
                for r in val:
                    probs=predict(model,batches[r['name']])
                    label=CLASSES[probs.argmax()]
                    hits+=int(label==r['action'])
                    nll=-np.log(max(1e-8,float(probs[CLASSES.index(r['action'])])))
                    losses.append(nll)
                    details.append(dict(variant=variant,seed=seed,fold=fold,video=r['name'],
                        actual=r['action'],predicted=label,nll=round(float(nll),7),
                        **{c:round(float(p),7) for c,p in zip(CLASSES,probs)}))
            counts.append(hits)
        model=fit(dev,batches,variant,42)
        torch.save(model.state_dict(),MODELS/(variant+'.pth'))
        entry=dict(variant=variant,inputs=DIMS[variant],parameters=sum(p.numel() for p in model.parameters()),
                   train_samples=sum(map(len,batches.values())),**{f'hits_{s}':h for s,h in zip(SEEDS,counts)},
                   accuracy=round(float(np.mean(counts)/len(dev)),6),nll=round(float(np.mean(losses)),6))
        summary.append(entry)
        print(entry,flush=True)
    save_rows(RESULTS/'cv_predictions.csv',details)
    save_rows(RESULTS/'cv_summary.csv',summary)
    winner=min(summary,key=lambda row:(-row['accuracy'],row['nll'],row['parameters']))['variant']
    (MODELS/'selection.json').write_text(json.dumps(dict(variant=winner,seed=42,epochs=EPOCHS,
        criterion='Highest mean video accuracy, then lowest mean log loss, then fewest parameters',
        classes=CLASSES),indent=2)+'\n')
    print('Selected before test:',winner)

if __name__=='__main__':
    main()

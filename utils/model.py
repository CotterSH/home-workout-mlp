"""All variants use the same PyTorch MLP. Only the input representation changes."""
import numpy as np
import torch
from torch import nn
from scripts.p2_create_dataset import windows, LENGTH, STRIDE
from utils.clips import CLASSES

DIMS={'xyz':2970,'joint4':4,'arm5':5,'full5':5}

def norm(x):
    return np.linalg.norm(x,axis=-1)

def angle(a,b,c):
    u,v=a-b,c-b
    cos=(u*v).sum(axis=-1)/np.maximum(norm(u)*norm(v),1e-8)
    return np.degrees(np.arccos(np.clip(cos,-1,1)))

def signals(x):
    shoulder=x[:,11:13].mean(1)
    pelvis=x[:,23:25].mean(1)
    knee=angle(x[:,23:25],x[:,25:27],x[:,27:29]).mean(1)
    elbow=angle(x[:,11:13],x[:,13:15],x[:,15:17]).mean(1)
    gap=norm(x[:,27]-x[:,28])/np.maximum(norm(shoulder-pelvis),1e-6)
    tilt=angle(shoulder,pelvis,pelvis+[0,1,0])
    arm=angle(x[:,23:25],x[:,11:13],x[:,13:15]).mean(1)
    return np.stack([knee,elbow,gap,tilt,arm],axis=1)

def design(x,variant):
    if len(x)<LENGTH:
        return np.empty((0,DIMS[variant]),np.float32)
    if variant=='xyz':
        return windows(x).reshape(-1,DIMS[variant])
    v=signals(x)
    blocks=[v] if variant=='full5' else [v[i:i+LENGTH] for i in range(0,len(v)-LENGTH+1,STRIDE)]
    lo,med,hi=np.percentile(np.stack(blocks),[10,50,90],axis=1)
    z=np.column_stack([hi[:,:3]-lo[:,:3],med[:,3],hi[:,4]])
    return (z/np.array([180,180,2,180,180]))[:,:DIMS[variant]].astype(np.float32)

def network(variant):
    return nn.Sequential(nn.Linear(DIMS[variant],128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,len(CLASSES)))

@torch.inference_mode()
def predict(model,batch):
    if not len(batch):return None
    return model(torch.from_numpy(batch)).softmax(dim=1).mean(dim=0).numpy()

def load_model(variant):
    from utils.clips import MODELS
    model=network(variant)
    model.load_state_dict(torch.load(MODELS/(variant+'.pth'),map_location='cpu',weights_only=True))
    return model.eval()

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from utils.clips import CLASSES
NAMES=['Squat','Push-up','Jumping jack']

def plot(rows,variants,folder):
    fig,axes=plt.subplots(1,len(variants),figsize=(6*len(variants),4.15),layout='constrained',squeeze=False)
    for ax,v in zip(axes[0],variants):
        subset=[r for r in rows if r['model']==v]
        unknown=any(r['predicted'] not in CLASSES for r in subset)
        cols=list(CLASSES)+(['Unclassified'] if unknown else [])
        m=np.zeros((3,len(cols)),int)
        for r in subset:
            m[CLASSES.index(r['actual']),cols.index(r['predicted'])]+=1
        ax.imshow(m,cmap='Blues',aspect='auto',vmin=0,vmax=max(1,m.sum(axis=1).max()))
        ax.set_xticks(range(len(cols)),NAMES+(['No pose'] if unknown else []))
        ax.set_yticks(range(3),NAMES)
        ax.set(xlabel='Prediction',ylabel='Actual')
        ax.set_title(f"{'Baseline' if v=='xyz' else 'Selected'} ({v})   {m.trace()}/{m.sum()}",pad=14,weight='bold',color='#123b62',fontsize=16)
        for (i,j),n in np.ndenumerate(m):
            ax.text(j,i,str(n),ha='center',va='center',fontsize=21,weight='bold',color='white' if n>m.sum(axis=1).max()*.55 else '#17385a')
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
    fig.savefig(folder/'confusion_matrix.png',dpi=155)
    plt.close(fig)

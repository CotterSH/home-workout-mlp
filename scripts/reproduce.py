"""Run the report from saved coordinates. No original videos are required."""
import sys
import subprocess
from utils.clips import ROOT

if __name__=='__main__':
    for cmd in ('p1_2_post_processing','p2_create_dataset','p3_train_mlp',
                'p4_predict','audit','crop_check','sensitivity','controls','robustness','wrist','reserve','recorded'):
        print('Running',cmd,flush=True)
        subprocess.run([sys.executable,'-m','scripts.'+cmd],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'-m','unittest','discover','-s','tests'],cwd=ROOT,check=True)

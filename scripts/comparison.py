"""Generate the appendix from three held-out examples with clip-level predictions."""
import argparse
import csv
import hashlib
from pathlib import Path
import cv2
import imageio_ffmpeg as ff
import numpy as np
from PIL import Image, ImageDraw
from scripts.render_motion import SIZE, RATE, BG, WHITE, BLUE, GOOD, BAD, SOFT, tr, names, put, face
from scripts.reserve_poses import manifest
from scripts.wrist import OUT

EXAMPLES = [('v_JumpingJack_g16_c01','crop'), ('v_BodyWeightSquats_g24_c01','crop'),
            ('v_PushUps_g18_c01','full')]


def canvas(rows, view, ix):
    im=Image.new('RGB',SIZE,BG)
    d=ImageDraw.Draw(im)
    base=rows['original']
    put(d,45,39,tr('추가 검증    /    UCF101','Extra evaluation    /    UCF101'),26,BLUE)
    put(d,1396,39,f'{ix:02d}   /   03',24,SOFT,True,'rt')
    put(d,45,111,tr('실제 동작    ','Actual    ')+names[base['actual']],38)
    put(d,829,129,tr('아래 35% 제거','Lower 35% removed') if view=='crop' else tr('원본','Full view'),23,SOFT,True,'rt')
    titles=[tr('기존 모델','Original'),tr('잘린 영상 추가 학습','Crop training'),
            tr('손목 통과 횟수 추가','Wrist crossings'),tr('조건부 선택','Conditional')]
    for i,k in enumerate(['original','control','cross','switch']):
        r=rows[k]
        col=GOOD if r['actual']==r['predicted'] else BAD
        y=125+146*i
        put(d,908,y,titles[i],24,SOFT)
        put(d,908,y+48,names[r['predicted']],35,col)
        put(d,1395,y+50,f"{float(r[r['predicted']]):.1%}",32,col,True,'rt')
    put(d,46,745,base['video'],21,SOFT,False)
    put(d,1395,745,tr('정답과 일치','Correct'),22,GOOD,True,'rt')
    put(d,1200,745,tr('오분류','Error'),22,BAD,True,'rt')
    return np.array(im)


def render(root,target):
    with (OUT/'reserve_predictions.csv').open() as f:
        records=list(csv.DictReader(f))
    meta={r['name']:r for r in manifest()}
    writer=ff.write_frames(str(target),SIZE,fps=RATE,macro_block_size=2,codec='libx264',quality=8,
                           pix_fmt_out='yuv420p',output_params=['-threads','4','-preset','veryfast'])
    writer.send(None)
    try:
        for ix,(name,view) in enumerate(EXAMPLES,1):
            rows={r['model']:r for r in records if r['video']==name and r['view']==view}
            src=root/meta[name]['file_path']
            if hashlib.sha256(src.read_bytes()).hexdigest()!=meta[name]['sha256']:
                raise ValueError(src)
            base=canvas(rows,view,ix)
            cap=cv2.VideoCapture(str(src))
            fps=cap.get(cv2.CAP_PROP_FPS)
            n=int(meta[name]['frames'])
            pos=-1
            steps=round(n*RATE/fps)
            print(name,steps,flush=True)
            for j in range(steps):
                while pos<min(n-1,int(j*fps/RATE)):
                    ok,frame=cap.read()
                    if not ok:
                        raise ValueError(name)
                    pos+=1
                x=frame[:round(frame.shape[0]*.65)] if view=='crop' else frame
                h,w=x.shape[:2]
                scale=min(790/w,520/h)
                w,h=round(w*scale),round(h*scale)
                left,top=45+(790-w)//2,188+(520-h)//2
                out=base.copy()
                out[top:top+h,left:left+w]=cv2.resize(x,(w,h))[:,:,::-1]
                entry=rows['original']
                tone=GOOD if entry['predicted']==entry['actual'] else BAD
                text=tr('기존 예측    ','Original    ')+names[entry['predicted']]
                patch=Image.new('RGB',(int(face(24,True).getlength(text))+36,48),BG)
                put(ImageDraw.Draw(patch),18,12,text,24,tone)
                tag=np.asarray(patch)
                out[top:top+48,left:left+tag.shape[1]]=tag
                writer.send(out.tobytes())
            cap.release()
            for _ in range(36):
                writer.send(out.tobytes())
    finally:
        writer.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('target',type=Path)
    args=parser.parse_args()
    render(args.root,args.target)

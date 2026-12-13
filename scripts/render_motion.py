"""Make a silent demo from raw clips, stored poses and verified video-level predictions."""
import argparse
import csv
from functools import lru_cache
import hashlib
from pathlib import Path
import os
import cv2
import imageio_ffmpeg as ff
import matplotlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from utils.clips import CLASSES,RESULTS,clips,raw_path
from utils.motion_view import project,draw_pose
from scripts.p1_2_post_processing import process
from scripts.p4_predict import selected,score
from utils.model import load_model,signals
from utils.window_scores import window_scores, nearest

SIZE=(1440,810)
RATE=30
BG='#0C1D32'
WHITE='#EFF6FC'
BLUE='#9AC8F4'
SOFT='#B0C2D6'
GOOD='#65E1C2'
BAD='#FF9F7D'
APPLE=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
fontfile=Path(os.environ.get('MOTION_FONT',str(APPLE)))
KO=fontfile.is_file()
def tr(a,b):return a if KO else b
names=dict(zip(CLASSES,tr(['스쿼트','팔굽혀펴기','팔벌려뛰기'],['Squat','Push-up','Jumping jack'])))
names['Unclassified']=tr('미분류','No prediction')

@lru_cache(None)
def face(size,bold):
    if KO:return ImageFont.truetype(str(fontfile),size,index=6 if bold and fontfile==APPLE else 0)
    name='DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    return ImageFont.truetype(str(Path(matplotlib.get_data_path())/'fonts/ttf'/name),size)
def put(d,x,y,t,size,c=WHITE,b=True,anchor='lt'):
    d.text((x,y),t,font=face(size,b),fill=c,anchor=anchor)
def title(public):
    return tr('UCF101    /    공개 테스트','UCF101    /    HELD-OUT CLIPS') if public else tr('직접 촬영    /    테스트','PERSONAL RECORDINGS    /    TEST')
def label(row,tone):
    word=tr('예측   ','Prediction   ')+names[row['predicted']]
    w=round(face(24,True).getlength(word))+36
    tag=Image.new('RGB',(w,48),BG)
    put(ImageDraw.Draw(tag),18,12,word,24,tone)
    return np.asarray(tag)

def layout(r,index,n,public):
    im=Image.new('RGB',SIZE,BG);d=ImageDraw.Draw(im)
    ok=r['actual']==r['predicted']
    c=GOOD if ok else BAD
    view = tr('정면','Front') if r['video'].endswith('_front') else tr('측면','Side') if r['video'].endswith('_side') else ''
    put(d,40,34,title(public)+'     '+view,24,BLUE)
    put(d,1210,36,r['video'],19,SOFT,False,'rt')
    put(d,1399,35,f'{index:02d}   /   {n:02d}',23,SOFT,True,'rt')
    put(d,40,103,tr('테스트 영상','Test clip'),25)
    put(d,749,103,tr('3D 관절 움직임','3D pose'),25)
    put(d,1100,103,tr('영상 전체 예측','Clip prediction'),25)
    put(d,1100,179,names[r['predicted']],47 if KO else 37,c)
    put(d,1100,260,tr('정답    ','Actual    ')+names[r['actual']],27 if KO else 22,WHITE)
    put(d,1100,318,tr('일치','Correct') if ok else tr('오분류','Incorrect'),25,c)
    for j,k in enumerate(CLASSES):
        y=419+j*82
        v=float(r[k])
        color=c if k==r['predicted'] else SOFT
        put(d,1100,y,names[k],22 if KO else 18,color)
        put(d,1400,y,f'{v:.1%}',22,color,True,'rt')
        d.rectangle([1100,y+38,1400,y+44],fill='#2A425D')
        if v>0.002:d.rectangle([1100,y+38,1100+round(300*v),y+44],fill=color)
    return np.array(im),label(r,c)

def checked_pose(row,posefile,model):
    with np.load(posefile,allow_pickle=False) as data:raw=data['xyz']
    if len(raw)!=int(row['frames']):raise ValueError('Frame count mismatch')
    actual=score(raw,model,row['model'])
    if actual['predicted']!=row['predicted'] or any(abs(actual[k]-float(row[k]))>2e-5 for k in CLASSES):
        raise ValueError('Prediction and coordinates differ. Rerun inference.')
    motion=process(raw)
    return project(motion,310,406),np.isfinite(raw).all((1,2)),signals(motion)[:,:3] if len(motion) else [],window_scores(model,motion,row['model'])

def score_strip(scores, actual, active):
    strip=Image.new('RGB',(1360,118),BG)
    d=ImageDraw.Draw(strip)
    if active is None:
        put(d,0,10,tr('분류에 사용한 구간 없음','Outside scored windows'),23,SOFT)
    else:
        row=scores[active]
        label=names[CLASSES[row.argmax()]]
        tone=GOOD if CLASSES[row.argmax()]==actual else BAD
        start=active*15
        put(d,0,10,tr(f'구간 예측    {start+1}–{start+30}프레임',f'Window    Frames {start+1}–{start+30}'),23)
        put(d,377,8,f'{label}    {max(row):.1%}',27,tone)
    put(d,1358,11,tr('영상 정답과 일치','Matches clip label'),20,GOOD,True,'rt')
    put(d,1145,11,tr('영상 정답과 다름','Differs from clip label'),20,BAD,True,'rt')
    for i,row in enumerate(scores):
        x0=int(1360*i/len(scores))
        x1=int(1360*(i+1)/len(scores))-3
        color=GOOD if CLASSES[row.argmax()]==actual else BAD
        d.rectangle((x0,61,max(x0,x1),80),fill=color)
        if active==i:
            d.rectangle((x0,88,max(x0,x1),94),fill=WHITE)
    return np.array(strip)


def render(sources,poses,predictions,target,public,display=None):
    import torch
    torch.set_num_threads(1)
    key=selected()
    model=load_model(key)
    with predictions.open(encoding='utf8') as f:
        rows=[r for r in csv.DictReader(f) if r['model']==key]
    rows.sort(key=lambda r:(r['video'].startswith('v_'),CLASSES.index(r['actual']),r['video']))
    if set(sources)!=set(poses) or set(sources)!={r['video'] for r in rows}:raise ValueError('Mismatched inputs')
    if len(rows)!=len(sources):raise ValueError('Duplicate prediction')
    target.parent.mkdir(parents=True,exist_ok=True)
    writer=ff.write_frames(str(target),SIZE,fps=RATE,macro_block_size=2,codec='libx264',quality=8,pix_fmt_out='yuv420p',
                          output_params=['-movflags','+faststart','-threads','4','-preset','veryfast'])
    writer.send(None)
    intro=Image.new('RGB',SIZE,BG);d=ImageDraw.Draw(intro)
    put(d,76,177,title(public) if public is not None else tr('운동 동작 분류    /    직접 촬영 6편과 공개 영상 2편','Exercise recognition'),30,BLUE)
    for i,k in enumerate(CLASSES):put(d,72,260+i*107,names[k],76)
    intro_bytes=intro.tobytes()
    frame_id=RATE*3
    try:
        for _ in range(frame_id):writer.send(intro_bytes)
        for index,r in enumerate(rows,1):
            name=r['video'];count=int(r['frames'])
            pts,valid,measures,scores=checked_pose(r,poses[name],model)
            base,tag=layout(r,index,len(rows),name.startswith('v_') if public is None else public)
            strips={}
            cap=cv2.VideoCapture(str(sources[name]))
            fps=cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or fps<=0:raise ValueError(name)
            steps=count if abs(fps-RATE)<.05 else round(count*RATE/fps)
            print(index,name,frame_id,steps,r['predicted'],flush=True)
            pos=-1
            try:
                for j in range(steps):
                    source_index=j if steps==count else min(count-1,int(j*fps/RATE))
                    while pos<source_index:
                        ok,frame=cap.read()
                        if not ok:raise ValueError('Truncated clip '+name)
                        pos+=1
                    canvas=base.copy()
                    h,w=frame.shape[:2];scale=min(666/w,500/h)
                    width,height=round(w*scale),round(h*scale)
                    x,y=40+(666-width)//2,154+(500-height)//2
                    canvas[y:y+height,x:x+width]=cv2.resize(display(name,frame,pos) if display else frame,(width,height))[:,:,::-1]
                    if width>=tag.shape[1] and height>=48:
                        canvas[y:y+48,x:x+tag.shape[1]]=tag
                    pane=canvas[158:564,746:1056]
                    if len(pts):draw_pose(pane,pts[pos],not valid[pos])
                    reading=Image.new('RGB',(320,88),BG);d=ImageDraw.Draw(reading)
                    if len(pts):
                        knee,elbow,gap=measures[pos]
                        line=tr(f'무릎  {knee:.0f}°     팔꿈치  {elbow:.0f}°',f'Knee {knee:.0f}°    Elbow {elbow:.0f}°')
                        put(d,160,7,line,22 if KO else 18,WHITE,True,'mt')
                        sub=tr(f'발목 간격   몸통의 {gap:.2f}배',f'Ankle gap / torso   {gap:.2f}')
                        put(d,160,51,sub if valid[pos] else tr('누락 구간 보정','Interpolated pose'),18,SOFT if valid[pos] else BAD,False,'mt')
                    else:put(d,160,23,tr('관절 미검출','No pose detected'),20,BAD,True,'mt')
                    canvas[570:658,742:1062]=np.asarray(reading)
                    active=nearest(pos,len(scores))
                    if active not in strips:
                        strips[active]=score_strip(scores,r['actual'],active)
                    canvas[675:793,40:1400]=strips[active]
                    writer.send(canvas.tobytes())
            finally:cap.release()
            hold=21 if r['predicted']==r['actual'] else 48
            for _ in range(hold):writer.send(canvas.tobytes())
            frame_id+=steps+hold
    finally:writer.close()
    print('Seconds',frame_id/RATE,'Errors',sum(r['actual']!=r['predicted'] for r in rows))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('target',type=Path)
    args=parser.parse_args()
    sources={};poses={}
    for r in clips():
        if r['split']!='test':continue
        path=args.root/r['file_path']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r['sha256']:raise ValueError(path)
        sources[r['name']]=path
        poses[r['name']]=raw_path(r)
    render(sources,poses,RESULTS/'test/predictions.csv',args.target,True)

if __name__=='__main__':
    main()

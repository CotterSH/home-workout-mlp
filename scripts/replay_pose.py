"""Render the synchronized 3D pose from stored coordinates, without source footage."""
import argparse
import ctypes as ct
from pathlib import Path
import sys
import numpy as np
from scripts.p1_2_post_processing import process
from utils.clips import CLASSES, DATA
from utils.model import load_model
from utils.window_scores import window_scores, nearest


def load_renderer():
    root = Path(__file__).resolve().parent
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    av = ct.CDLL(str(root / ("avatar" + suffix))).avatar
    av.restype = None
    av.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p,
                   ct.c_float, ct.c_float]
    return av


class Pose:
 def __init__(self,x,a=20,tilt=7):
  a,t=np.deg2rad([a,tilt]);C,S=np.cos,np.sin
  X,Y,Z=x.transpose(2,0,1);xx=X*C(a)+Z*S(a);zz=Z*C(a)-X*S(a)
  p=np.stack((xx,-Y*C(t)-zz*S(t),-zz*C(t)+Y*S(t)),axis=2)
  self.p=p
  q=p[:,[0,7,8,11,12,13,14,15,16,19,20,23,24,25,26,27,28,31,32],:2]
  lo,hi=q.min((0,1)),q.max((0,1))
  self.mid=(lo+hi)/2
  self.span=hi-lo+np.array([.33,.34])
 def draw(self,can,j,x,y,w,h,av):
  scale=min((w-34)/self.span[0],(h-32)/self.span[1])
  u=np.array(self.p[j],dtype=np.float32);u[:,:2]-=self.mid
  u*=scale;u[:,:2]+=[w/2,h/2]
  pane=can[y:y+h,x:x+w];floor=(.046-self.mid[1])*scale+h/2
  av(pane.ctypes.data,w,h,can.strides[0],u.ctypes.data,scale,float(min(h-14,floor)))


def main():
    import imageio_ffmpeg as ff
    import cv2
    import torch

    # Keep the same camera direction and scale for each clip as in the submitted demo.
    keys = [c + "_" + v for c in CLASSES for v in ("front", "side")]
    keys.extend(["v_JumpingJack_g03_c01", "v_JumpingJack_g05_c01"])
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("clip", choices=keys)
    arg.add_argument("output", type=Path)
    opt = arg.parse_args()
    if opt.output.suffix.lower() != ".mp4" or opt.output.exists():
        arg.error("Choose a new .mp4 output file.")
    torch.set_num_threads(1)
    i = keys.index(opt.clip)
    src = DATA / ("recorded" if i < 6 else "poses") / (opt.clip + ".npz")
    with np.load(src, allow_pickle=False) as a:
        motion = process(a["xyz"])
    scores = window_scores(load_model("joint4"), motion, "joint4")
    avg = scores.mean(0)
    print("Clip:", CLASSES[avg.argmax()], f"{avg.max():.1%}")
    pose = Pose(motion, [26, 20, 47, -19, 21, 32, 20, 24][i], 17 if i in (2, 3) else 6)
    draw = load_renderer()
    opt.output.parent.mkdir(parents=True, exist_ok=True)
    writer = ff.write_frames(str(opt.output), (896, 832), fps=30,
                             codec="libx264", pix_fmt_out="yuv420p", quality=8)
    writer.send(None)
    try:
        for k in range(len(motion)):
            can = np.full((832, 896, 3), (242, 245, 249), np.uint8)
            pose.draw(can, k, 26, 86, 844, 660, draw)
            active = nearest(k, len(scores))
            for label, pred, y in [("Clip", avg, 62),
                                   ("Window", scores[active] if active is not None else None, 797)]:
                if pred is None:
                    continue
                line = f"{label}   {CLASSES[pred.argmax()]}   {pred.max():.1%}"
                cv2.putText(can, line, (36, y), cv2.FONT_HERSHEY_SIMPLEX,
                            1.02, (25, 31, 40), 2, cv2.LINE_AA)
            writer.send(memoryview(can))
    finally:
        writer.close()


if __name__ == "__main__":
    main()

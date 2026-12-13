"""Orthographic projection of the measured 3D keypoints for a synced companion view."""
import numpy as np

def project(x,width,height):
    if len(x)==0:
        return np.empty((0,33,2),dtype=np.int32)
    # Apply the same small yaw and constant scale to every frame of a clip.
    # Never fit poses to each frame individually: this would erase real movement.
    angle=np.deg2rad(-16)
    points=np.stack((x[:,:,0]*np.cos(angle)+x[:,:,2]*np.sin(angle),-x[:,:,1]),-1)
    lo,hi=points.min((0,1)),points.max((0,1))
    extent=np.maximum(hi-lo,1e-6)
    scale=np.min((np.array([width,height])-36)/extent)
    return np.rint((points-(lo+hi)/2)*scale+[width/2,height/2]).astype(np.int32)

def draw_pose(canvas,points,imputed):
    import cv2
    aa=cv2.LINE_AA
    upper=(165,209,255)
    lower=(94,230,204)
    neutral=(221,238,250)
    muted=(166,174,185)
    def link(a,b,color,weight=5):
        cv2.line(canvas,tuple(a),tuple(b),muted if imputed else color,weight,aa)
    shoulder=(points[11]+points[12])//2
    hip=(points[23]+points[24])//2
    head=(points[7]+points[8])//2
    link(shoulder,hip,neutral,4)
    link(shoulder,head,upper,4)
    for seq,color in [([15,13,11,12,14,16],upper),([11,23,24,12],neutral),
                      ([31,27,25,23],lower),([32,28,26,24],lower)]:
        for a,b in zip(seq,seq[1:]):
            link(points[a],points[b],color)
    for i in [11,12,13,14,15,16,23,24,25,26,27,28]:
        cv2.circle(canvas,tuple(points[i]),5,muted if imputed else neutral,-1,aa)
    radius=int(np.clip(np.linalg.norm(head-shoulder)*.39,6,15))
    cv2.circle(canvas,tuple(head),radius,muted if imputed else upper,-1,aa)

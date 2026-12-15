"""Map existing MoGe crops into full-frame coordinates. Diagnostic only, never overwrite global depth."""
from pathlib import Path
import numpy as np
import cv2 as cv
import argparse,json

def map_xy(x,y,rect,shape):
    x0,y0,w,h=rect
    return (x+.5-x0)*shape[1]/w-.5,(y+.5-y0)*shape[0]/h-.5

def fit(x,y):
    # Robust affine Z calibration on preselected support only.
    if len(x)<20 or np.ptp(x)<1e-8: raise ValueError('Insufficient depth support')
    keep=np.ones(len(x),bool)
    for _ in range(5):
        if keep.sum()<20 or np.ptp(x[keep])<1e-8: raise ValueError('Degenerate support')
        a,b=np.polyfit(x[keep],y[keep],1)
        err=a*x+b-y
        keep=abs(err-np.median(err))<=max(1e-7,3*1.4826*np.median(abs(err-np.median(err))))
    if a<=0: raise ValueError('Depth reversal')
    return a,b

def compare(full,local,rect,full_size,anchors=None):
    G=np.load(full,allow_pickle=False)
    L=np.load(local,allow_pickle=False)
    d,l=G['depth'],L['depth']
    w,h=full_size
    x,y,r,b=rect
    if not (0<=x<r<=w and 0<=y<b<=h):raise ValueError('Expected left top right bottom inside source')
    if abs((r-x)*l.shape[0]/((b-y)*l.shape[1])-1)>.005 or abs(w*d.shape[0]/(h*d.shape[1])-1)>.005:raise ValueError('Unexpected aspect ratio')
    v,u=np.indices(l.shape,dtype=np.float32)
    xx=x+(u+.5)*(r-x)/l.shape[1]-.5
    yy=y+(v+.5)*(b-y)/l.shape[0]-.5
    mx,my=map_xy(xx,yy,(0,0,w,h),d.shape)
    global_z=cv.remap(d,mx,my,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    valid=L['mask'].astype(bool)&(cv.remap(G['mask'].astype('f'),mx,my,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)>.999)
    valid&=np.isfinite(l)&np.isfinite(global_z)&(l>0)&(global_z>0)
    if anchors:
        train=np.zeros_like(valid)
        for x1,y1,x2,y2 in anchors:
            train|=(xx>=x1)&(xx<x2)&(yy>=y1)&(yy<y2)
    else:
        train=(u<.12*l.shape[1])|(u>.88*l.shape[1])|(v<.12*l.shape[0])|(v>.88*l.shape[0])
    test=valid&~train
    train&=valid
    if test.sum()<20: raise ValueError('Insufficient held-out support')
    sub=np.flatnonzero(train)[::max(1,int(train.sum())//50000)]
    a,b0=fit(l.ravel()[sub].astype(float),global_z.ravel()[sub].astype(float))
    z=a*l+b0
    if np.min(z[valid])<=0:raise ValueError('Invalid aligned depth')
    F=G['intrinsics'][0,0]*w
    err=F*abs(z-global_z)/global_z
    return dict(local_to_source=[[float((r-x)/l.shape[1]),0,float(x+.5*(r-x)/l.shape[1]-.5)],[0,float((b-y)/l.shape[0]),float(y+.5*(b-y)/l.shape[0]-.5)]],
        scale=float(a),offset=float(b0),support=int(train.sum()),heldout=int(test.sum()),
        disagreement_source_px_p50_p90=np.percentile(err[test],[50,90]).tolist())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('full');p.add_argument('local')
    p.add_argument('--size',type=int,nargs=2,required=True,help='Source width height')
    p.add_argument('--rect',type=int,nargs=4,required=True,help='Source left top right bottom, half-open')
    p.add_argument('--support',type=int,nargs=4,action='append',help='Source left top right bottom, repeat for each opaque support')
    a=p.parse_args()
    print(json.dumps(compare(a.full,a.local,a.rect,a.size,a.support),indent=2,allow_nan=False))

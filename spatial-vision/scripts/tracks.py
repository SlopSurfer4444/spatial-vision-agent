"""One continuous shot. Extract exact frame indices, track features and audit held-out reprojection."""
import argparse, csv, json
from pathlib import Path
import cv2 as cv
import numpy as np

def extract(a):
    cap=cv.VideoCapture(str(a.video))
    if not cap.isOpened(): raise ValueError('Cannot open video')
    start,end=a.frames[0],a.frames[-1]
    if start<0 or sorted(set(a.frames))!=a.frames or len(a.frames)<2: raise ValueError('Need increasing frame indices')
    a.out.mkdir(exist_ok=False,parents=True)
    cap.set(cv.CAP_PROP_POS_FRAMES,start)
    if round(cap.get(cv.CAP_PROP_POS_FRAMES))!=start: raise ValueError('Unreliable seek')
    frames=[]
    for i in range(start,end+1):
        if not cap.grab(): raise ValueError('Missing frame '+str(i))
        if i not in a.frames: continue
        ok,im=cap.retrieve()
        if not ok: raise ValueError('Decode failed')
        h,w=im.shape[:2]
        im=cv.resize(im,(a.width,round(a.width*h/w)),interpolation=cv.INTER_AREA)
        if not cv.imwrite(str(a.out/f'{i:06}.png'),im): raise IOError(i)
        frames.append(cv.cvtColor(im,cv.COLOR_BGR2GRAY))
    meta=dict(video=str(a.video),frames=a.frames,fps=cap.get(cv.CAP_PROP_FPS),original=[w,h],size=list(frames[0].shape[::-1]),roi=a.roi)
    cap.release()
    mask=np.zeros_like(frames[0])
    x,y,r,b=a.roi or [0,0,*meta['size']]
    if not (0<=x<r<=mask.shape[1] and 0<=y<b<=mask.shape[0]): raise ValueError('bad ROI')
    mask[y:b,x:r]=255
    p=cv.goodFeaturesToTrack(frames[0],1200,.002,10,mask=mask,blockSize=7)
    if p is None: raise ValueError('No corners')
    meta['detected']=len(p)
    tracks=[p]
    keep=np.ones(len(p),bool)
    opts=dict(winSize=(25,25),maxLevel=4)
    for left,right in zip(frames,frames[1:]):
        q,s,e=cv.calcOpticalFlowPyrLK(left,right,p,None,**opts)
        back,t,_=cv.calcOpticalFlowPyrLK(right,left,q,None,**opts)
        keep&=(s[:,0]>0)&(t[:,0]>0)&(np.linalg.norm(back-p,axis=2)[:,0]<.8)&(e[:,0]<16)
        keep&=((q[:,0,:]>=4)&(q[:,0,:]<np.array(meta['size'])-4)).all(1)
        tracks.append(q)
        p=q
    pts=np.array(tracks)[:,keep,0,:]
    if pts.shape[1]<16: raise ValueError('Too few consistent tracks. Check cut or reduce stride.')
    np.save(a.out/'points.npy',pts)
    meta['survived']=pts.shape[1]
    (a.out/'shot.json').write_text(json.dumps(meta,indent=2))
    print(meta)

def audit(a):
    pts=np.load(a.out/'points.npy',allow_pickle=False)
    meta=json.loads((a.out/'shot.json').read_text())
    w,h=meta['size']
    src=pts[0]
    train=np.arange(len(src))%2==0
    H,inliers=cv.findHomography(src[train],pts[-1,train],cv.RANSAC,1.5)
    if H is None:raise ValueError('No homography')
    pred=cv.perspectiveTransform(src[:,None],H)[:,0]
    values={'motion':np.linalg.norm(pts[-1]-src,axis=1),'H_error':np.linalg.norm(pred-pts[-1],axis=1)}
    if a.da:
        z=np.load(a.da,allow_pickle=False)
        dep,K,E=z['depth'],z['intrinsics'],z['extrinsics']
        files=json.loads(z['metadata'].item())['inputs']
        if [Path(s).resolve() for s in files]!=[(a.out/f'{n:06}.png').resolve() for n in meta['frames']]:
            raise ValueError('DA3 inputs must match extracted frames in order')
        dh,dw=dep.shape[-2:]
        scale=np.array([dw/w,dh/h])
        if abs(scale[0]/scale[1]-1)>.02: raise ValueError('Check DA crop')
        uv=(src+.5)*scale-.5
        d=dep[0][tuple(np.rint(uv).astype(int).T[::-1])]
        xyz=(np.c_[uv,np.ones(len(uv))]@np.linalg.inv(K[0]).T)*d[:,None]
        world=(xyz-E[0,:3,3])@E[0,:3,:3]
        proj=(world@E[-1,:3,:3].T+E[-1,:3,3])@K[-1].T
        if not (np.all(proj[:,2]>0) and np.all(d>0)): raise ValueError('Invalid depth')
        estimate=(proj[:,:2]/proj[:,2:]+.5)/scale-.5
        values['DA_error']=np.linalg.norm(estimate-pts[-1],axis=1)
    print('H inliers',int(inliers.sum()),'/',int(train.sum()),'test',sum(~train))
    for k,v in values.items():print(k,'p50 p90 max',np.round(np.percentile(v[~train],[50,90,100]),3))
    with open(a.out/('audit_da.csv' if a.da else 'audit.csv'),'w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['train','x0','y0','x1','y1',*values])
        wr.writerows(np.c_[train,src,pts[-1],*values.values()])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--video',type=Path)
    p.add_argument('--frames',type=int,nargs='+')
    p.add_argument('--width',type=int,default=1280)
    p.add_argument('--roi',type=int,nargs=4,metavar=('X','Y','RIGHT','BOTTOM'))
    p.add_argument('--da',type=Path)
    args=p.parse_args()
    if args.video:
        if not args.frames:p.error('Need --frames')
        extract(args)
    audit(args)

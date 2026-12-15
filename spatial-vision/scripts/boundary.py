"""Sample a guided dark line along horizontal image rows. No topology classification."""
import argparse,csv,json
from pathlib import Path
import cv2 as cv
import numpy as np

def measure(gray,guide,radius,flank,mg=None):
    rows=[]
    g=np.array(guide,float).reshape(-1,2)
    if len(g)<2 or np.any(np.diff(g[:,1])<=0): raise ValueError('Need increasing y anchors')
    if not 0<radius<flank or flank<3: raise ValueError('Require 0 < radius < flank and flank >= 3')
    h,w=gray.shape
    if mg is not None:
        N,D,M=mg['normal'],mg['depth'],mg['mask']
        if D.shape!=(h,w) or N.shape!=(h,w,3) or M.shape!=(h,w): raise ValueError('MoGe and RGB must be registered')
        f=float(mg['intrinsics'][0,0])*w
    for y in range(int(np.ceil(g[0,1])),int(np.floor(g[-1,1]))+1):
        cx=round(np.interp(y,g[:,1],g[:,0]))
        if not (0<=y<h and radius+flank+1<=cx<w-radius-flank-1): raise ValueError('Guide too close to boundary')
        v=gray[y].astype(float)
        x=int(cx-radius+v[cx-radius:cx+radius+1].argmin())
        l,r=x-flank,x+flank
        left,right=[np.median(v[k-1:k+2]) for k in (l,r)]
        delta=min(left,right)-v[x]
        threshold=v[x]+delta/2
        a=b=x
        while a>l and v[a-1]<threshold:a-=1
        while b<r and v[b+1]<threshold:b+=1
        valid=delta>0 and abs(x-cx)<radius and a>l and b<r
        row=dict(y=y,x=x,offset=x-cx,contrast=float(delta),width_x=b-a+1 if valid else None)
        if mg is not None:
            row.update(z_residual_px=None,normal_deg=None)
            if M[y,l:r+1].all() and np.isfinite(D[y,l:r+1]).all() and D[y,l:r+1].min()>0:
                u,N0,t=N[y,[l,x,r]].astype(float)
                avg=u+t
                norm=np.linalg.norm(avg)*np.linalg.norm(N0)
                if norm>1e-8:
                    row['normal_deg']=float(np.degrees(np.arccos(np.clip(avg@N0/norm,-1,1))))
                zl,z,zr=D[y,[l,x,r]].astype(float)
                row['z_residual_px']=float(f*(z-(zl+zr)/2)/z)
        rows.append(row)
    return rows

def summary(rows,contrast):
    good=[r for r in rows if r['width_x'] is not None and r['contrast']>=contrast]
    result=dict(total=len(rows),detected=len(good))
    for k in ('contrast','width_x','z_residual_px','normal_deg'):
        v=[r[k] for r in good if r.get(k) is not None]
        if v:
            result[k]=round(float(np.median(v)),4)
            if k=='z_residual_px':
                result['valid_mg']=len(v)
                result['positive_fraction']=round(float((np.array(v)>0).mean()),3)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image')
    p.add_argument('--guide',nargs='+',type=float,required=True,help='x1 y1 x2 y2 ... in image pixels')
    p.add_argument('--radius',type=int,default=4)
    p.add_argument('--flank',type=int,default=7)
    p.add_argument('--contrast',type=float,default=20)
    p.add_argument('--mg',type=Path)
    p.add_argument('--csv',type=Path)
    args=p.parse_args()
    gray=cv.imread(args.image,cv.IMREAD_GRAYSCALE)
    if gray is None:p.error('Unreadable image')
    mg=np.load(args.mg,allow_pickle=False) if args.mg else None
    data=measure(gray,args.guide,args.radius,args.flank,mg)
    print(json.dumps(summary(data,args.contrast),allow_nan=False))
    if args.csv:
        with args.csv.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0].keys())
            w.writeheader()
            w.writerows(data)

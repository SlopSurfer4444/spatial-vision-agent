"""Conservative local residuals from two registered crops. Z only, on the full MoGe grid."""
import argparse, json
from pathlib import Path
import cv2 as cv
import numpy as np
from crops import fit

def read(path):
    with np.load(path,allow_pickle=False) as g:
        z=g['depth'].astype('f')
        if z.ndim!=2 or g['mask'].shape!=z.shape:raise ValueError('Need a single MoGe prediction')
        return z,g['mask'].astype(bool)&np.isfinite(z)&(z>0),g['intrinsics']

def region(shape,poly):
    p=np.asarray(poly,dtype=np.int32)
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<3 or (p<0).any() or (p>=shape[::-1]).any():raise ValueError('Polygon outside full grid')
    return cv.fillPoly(np.zeros(shape,'uint8'),[p],1).astype(bool)

def register(base,valid,path,rect,support):
    x,y,r,b=rect
    local,ok,_=read(path)
    if not (0<=x<r<=base.shape[1] and 0<=y<b<=base.shape[0]): raise ValueError('Bad crop bounds')
    if abs((r-x)*local.shape[0]/((b-y)*local.shape[1])-1)>.005:raise ValueError('Crop aspect mismatch')
    z=np.zeros_like(base)
    mask=np.zeros_like(valid)
    z[y:b,x:r]=cv.resize(local,(r-x,b-y),interpolation=cv.INTER_LINEAR)
    mask[y:b,x:r]=cv.resize(ok.astype('f'),(r-x,b-y),interpolation=cv.INTER_LINEAR)>.999
    mask&=valid&np.isfinite(z)
    train=mask&support
    a,c=fit(z[train].astype(float),base[train].astype(float))
    z=a*z+c
    mask&=(z>0)&np.isfinite(z)
    return z,mask,dict(scale=float(a),offset=float(c),support=int(train.sum()))

def anchored(base,locals_,valid,sigma,fade):
    # Remove large-scale disagreement before testing the sign shared by the two scales.
    if len(locals_)!=2 or sigma<=0 or fade<=0:raise ValueError('Two scales and positive sigma/fade required')
    yy,xx=np.nonzero(valid)
    if len(xx)<50:raise ValueError('Insufficient coverage')
    X=np.column_stack([np.ones(len(xx)),(xx-xx.mean())/max(1.,xx.std()),(yy-yy.mean())/max(1.,yy.std())])
    if np.linalg.matrix_rank(X)<3:raise ValueError('Collinear support')
    def blur(a):
        return cv.GaussianBlur(a,(0,0),sigma,borderType=cv.BORDER_CONSTANT)
    mass=blur(valid.astype('f'))[valid]
    d=[]
    for z in locals_:
        raw=(z[valid]-base[valid]).astype(float)
        # Discard shift and tilt even near irregular mask boundaries.
        raw-=X@np.linalg.lstsq(X,raw,rcond=None)[0]
        layer=np.zeros(base.shape,'f')
        layer[valid]=raw
        d.append(raw-blur(layer)[valid]/mass)
    u,v=d
    t=np.clip((cv.distanceTransform(valid.astype('uint8'),cv.DIST_L2,5)[valid]-1)/fade,0,1)
    w=t*t*(3-2*t)*(u*v>0)
    # Use the smaller of the two residuals, and keep zero moments on the support.
    raw=np.sign(u)*np.minimum(abs(u),abs(v))
    out=np.zeros_like(base)
    if np.count_nonzero(w)>20:
        sv=np.sqrt(w)
        coef=np.linalg.lstsq(X*sv[:,None],raw*sv,rcond=None)[0]
        out[valid]=w*(raw-X@coef)
    return out,dict(common=int(len(xx)),agree=float(np.mean(u*v>0)),changed=int(np.count_nonzero(out)),moment=float(np.max(abs(X.T@out[valid]))/len(xx)))

def fuse(full,inputs,cfg):
    z,m,K=read(full)
    if list(z.shape[::-1])!=cfg['size']:raise ValueError('Config must use full prediction pixels')
    support=np.zeros_like(m)
    for p in cfg['support']:support|=region(z.shape,p)
    if len(inputs)!=2 or len(cfg['rects'])!=2 or cfg['rects'][0]==cfg['rects'][1]:raise ValueError('Two distinct registered crops required')
    pairs=[register(z,m,path,rect,support) for path,rect in zip(inputs,cfg['rects'])]
    common=m & pairs[0][1] & pairs[1][1]
    result=z.copy()
    meta=dict(registration=[p[2] for p in pairs],zones={})
    used=np.zeros_like(m)
    for name,p in cfg['zones'].items():
        mask=region(z.shape,p)
        if (mask&used).any():raise ValueError('Overlapping editing regions')
        used|=mask
        valid=mask&common
        layer,report=anchored(z,[p[0] for p in pairs],valid,cfg.get('sigma',12),cfg.get('fade',10))
        result[valid]+=layer[valid]
        meta['zones'][name]=report
    if not (result[m]>0).all():raise ValueError('Invalid depth')
    return z,result,m,K,meta,pairs

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('full');p.add_argument('crops',nargs=2)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    cfg=json.loads(a.config.read_text(encoding='utf-8-sig'))
    z,result,m,K,meta,_=fuse(a.full,a.crops,cfg)
    meta.update(inputs=[a.full,*a.crops],config=cfg)
    with a.out.open('xb') as f:np.savez_compressed(f,depth=result,original=z,mask=m,intrinsics=K,metadata=json.dumps(meta))
    print(json.dumps(meta,ensure_ascii=False))

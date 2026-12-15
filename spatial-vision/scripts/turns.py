"""Evaluate the turn of MoGe normals across matched profiles against two other observations."""
import argparse,json,csv
from pathlib import Path
import numpy as np

def measure(path,zone,shift,d):
    with np.load(path,allow_pickle=False) as g:
        N=g['normal']
        valid=g['mask'].astype(bool)
    if zone['axis']=='x':
        N=N.transpose(1,0,2)
        valid=valid.T
    elif zone['axis']!='y':raise ValueError('Specify x or y')
    pts=np.asarray(zone['xy'],float)
    if zone['axis']=='x':pts=pts[:,::-1]
    x,y=pts.T
    if np.any(np.diff(x)<=0):raise ValueError('Guide must increase along the profile sequence')
    a=[]
    for i in range(int(x[0]),int(x[-1])+1,zone.get('step',5)):
        k=round(np.interp(i,x,y)+shift)
        if i<3 or i+3>=N.shape[1] or k-d<2 or k+d+2>=len(N):raise ValueError('Profile out of bounds')
        normals=[]
        for j in (k-d,k+d):
            sl=np.s_[j-2:j+3,i-3:i+4]
            n=N[sl][valid[sl]]
            if len(n)<30 or not np.isfinite(n).all():break
            v=n.mean(0)
            if np.linalg.norm(v)<.5:break
            normals.append(v/np.linalg.norm(v))
        a.append(float(np.degrees(np.arccos(np.clip(normals[0]@normals[1],-1,1)))) if len(normals)==2 else np.nan)
    return np.array(a)

def evaluate(config,root):
    names=list(config['sources'])
    refs=config['controls']
    if len(refs)!=2 or refs[0]==refs[1] or not set(refs)<=set(names):raise ValueError('Need two different control frames')
    if len(set((root/p).resolve() for p in config['sources'].values()))!=len(names):raise ValueError('Duplicate inputs')
    for zone,c in config['zones'].items():
        for d in c['offsets']:
            if d<3:raise ValueError('Offsets must keep the two samples separate')
            vectors={n:measure(root/p,c,c.get('shift',{}).get(n,0),d) for n,p in config['sources'].items()}
            good=np.isfinite(np.stack(list(vectors.values()))).all(0)
            if good.sum()<10:raise ValueError('Too few shared profiles')
            for n,v in vectors.items():
                err=[abs(v[good]-vectors[ref][good]) for ref in refs]
                yield [zone,d,n,len(v),int(good.sum()),*np.round([np.median(v[good]),np.median(err[0]),np.median(err[1]),np.percentile(err[1],90)],3)]

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    cfg=json.loads(args.config.read_text(encoding='utf-8-sig'))
    rows=list(evaluate(cfg,args.config.parent))
    with args.out.open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['zone','offset','source','total','shared','turn_deg','selection_median_deg','holdout_median_deg','holdout_p90_deg'])
        w.writerows(rows)

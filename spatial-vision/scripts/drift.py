"""Compare a set of edits to one original on guided, signed edges. No local warping."""
import cv2 as cv
import argparse, csv, json
from pathlib import Path
import numpy as np

def scan(im, zone):
    # Every guide point is x,y in the reference raster, increasing along the scan index.
    pts=np.asarray(zone['xy'],float)
    if zone['axis']=='y': im=im.T;pts=pts[:,::-1]
    elif zone['axis']!='x':raise ValueError('Specify x or y for the sampling direction')
    x,y=pts.T
    if len(pts)<2 or np.any(np.diff(y)<=0):raise ValueError('Order anchors along scan index')
    r=zone['radius']
    sign=zone['sign']
    if sign not in (-1,1) or r<2:raise ValueError('Specify edge polarity and positive radius')
    result={}
    for i in range(int(np.ceil(y[0])),int(np.floor(y[-1]))+1):
        cx=round(np.interp(i,y,x))
        if not (0<=i<len(im) and r+2<=cx<im.shape[1]-r-2):raise ValueError('Out of bounds')
        v=im[i,cx-r-2:cx+r+3].astype(float)
        score=sign*(v[4:]-v[:-4])
        k=score.argmax()
        if score[k]>=zone.get('threshold',20) and 0<k<2*r:
            result[i]=(int(cx-r+k),float(score[k]))
    return result,int(np.floor(y[-1])-np.ceil(y[0])+1)

def read(path):
    im=cv.imread(str(path),cv.IMREAD_GRAYSCALE)
    if im is None:raise ValueError(str(path))
    return im

def compare(ref,edits,config):
    im=read(ref)
    h,w=im.shape
    if config['size']!=[w,h]:raise ValueError('Guide raster mismatch')
    for edit in edits:
        b=read(edit)
        if abs(b.shape[1]*h/(w*b.shape[0])-1)>.01:raise ValueError('Aspect mismatch. Register on fixed anchors first.')
        b=cv.resize(b,(w,h),interpolation=cv.INTER_AREA if b.shape[1]>=w else cv.INTER_LINEAR)
        for name,zone in config['zones'].items():
            src,n=scan(im,zone)
            dst,_=scan(b,zone)
            both=sorted(src.keys()&dst.keys())
            dx=np.array([dst[i][0]-src[i][0] for i in both])
            gain=np.array([dst[i][1]/src[i][1] for i in both])
            row=dict(edit=Path(edit).stem,zone=name,guide_count=n,source_count=len(src),paired=len(both),coverage=round(len(both)/n,3),median_abs=None,p90_abs=None,max_abs=None,contrast_ratio=None)
            if both:
                row.update(median_abs=float(np.median(abs(dx))),p90_abs=round(float(np.percentile(abs(dx),90)),2),max_abs=int(max(abs(dx))),contrast_ratio=round(float(np.median(gain)),3))
            # A second similarly strong edge nearby can be a highlight or a second lip.
            # Keep the original result, explicitly count ambiguous pairings.
            ambiguous=0
            for i in both:
                for image,obs in ((im,src),(b,dst)):
                    x,score=obs[i]
                    trace=(image if zone['axis']=='x' else image.T)[i].astype(float)
                    idx=np.arange(max(2,x-16),min(len(trace)-2,x+17))
                    idx=idx[abs(idx-x)>=6]
                    if np.any(zone['sign']*(trace[idx+2]-trace[idx-2])>=.8*score):
                        ambiguous+=1
                        break
            row['ambiguous_fraction']=round(ambiguous/len(both),3) if both else None
            yield row

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('ref',type=Path);p.add_argument('edits',type=Path,nargs='+')
    p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    cfg=json.loads(args.config.read_text(encoding='utf-8-sig'))
    rows=list(compare(args.ref,args.edits,cfg))
    with args.out.open('x',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)

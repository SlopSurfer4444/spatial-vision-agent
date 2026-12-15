"""Use python vision.py --help. Uses two existing Windows virtual environments."""
from pathlib import Path
import os,sys,subprocess,argparse,json,time
root=Path(os.environ.get('SPATIAL_VISION_ROOT',Path.home() / 'spatial-vision'))
helpers=('tracks','boundary','drift','crops','nest','turns','extents','contours')
if len(sys.argv)>1 and sys.argv[1] in helpers:
 exe=root/'moge-env'/'Scripts'/'python.exe'
 if not exe.is_file():sys.exit(f'Missing {exe}. Set SPATIAL_VISION_ROOT or run install.ps1.')
 sys.exit(subprocess.call([str(exe),'-B',str(Path(__file__).with_name(sys.argv[1]+'.py')),*sys.argv[2:]]))
p=argparse.ArgumentParser(description="Local shape analysis. One MoGe output per photo or one DA3 output for the set.",epilog="Additional commands: "+", ".join(helpers)+". Use COMMAND --help.")
p.add_argument('model',choices=['mg','ml','dl','dg','section'])
p.add_argument('images',nargs='+',type=Path)
p.add_argument('--out',type=Path)
p.add_argument('--size',type=int,help='MoGe tokens or DA3 process_res')
p.add_argument('--steps',type=int,default=5)
p.add_argument('--x',nargs='+',type=int)
p.add_argument('--rows',nargs=2,type=int,metavar=('START','STOP'))
p.add_argument('--threshold',type=float,default=.35)
p.add_argument('--view',type=int,default=0)
p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
args=p.parse_args()
mode=args.model
if not all(i.is_file() for i in args.images):p.error('Missing input')
if not args.worker:
 env='da3' if mode.startswith('d') else 'moge-env'
 exe=root/env/'Scripts/python.exe'
 if not exe.is_file():p.error('Missing environment '+str(exe))
 sys.exit(subprocess.call([str(exe),'-u',__file__,'--worker',*sys.argv[1:]]))
import numpy as np
if mode=='section':
 if not args.x or not args.rows:p.error('Specify --x and --rows')
 for path0 in args.images:
  with np.load(path0,allow_pickle=False) as src:
   d=src['depth'];normal=src['normal'] if 'normal' in src else None
   if d.ndim==3:d=d[args.view]
   start,stop=args.rows
   if not 0<=start<stop<=d.shape[0]:p.error('Rows outside depth')
   for col in args.x:
    if not 4<=col<d.shape[1]-4:p.error('Need four pixels on each side')
    sl=np.s_[start:stop,col-4:col+5]
    profile=np.nanmedian(d[sl],axis=1)
    if not np.all(np.isfinite(profile)):p.error('Nonfinite depth')
    row=dict(file=str(path0),view=args.view,x=col,start=start,stop=stop,depth=profile.tolist())
    if normal is not None:
     ny=-normal[sl][:,:,1].mean(1)
     row.update(minus_ny=ny.tolist(),width=int((ny>args.threshold).sum()),peak_y=start+int(ny.argmax()),threshold=args.threshold)
    print(json.dumps(row,allow_nan=False))
 sys.exit()
if not args.out:p.error('Specify --out directory')
if args.steps<0 or (args.size is not None and args.size<=0):p.error('Bad size or steps')
args.out.mkdir(parents=True,exist_ok=True)
os.environ['HF_HUB_OFFLINE']='1'
os.environ.setdefault('TRITON_CACHE_DIR',str((args.out/'cache').resolve()))
import torch
from PIL import Image
size=args.size or (3600 if mode[0]=='m' else (1008 if len(args.images)==1 else 588))
jobs=[[i] for i in args.images] if mode[0]=='m' else [args.images]
def path(i):return str(i.resolve())
if mode[0]=='m':
 from moge.model.v3 import MoGeModel
 model=MoGeModel.from_pretrained(str(root/f'weights/microsoft/moge-3-vit{mode[-1]}/model.pt')).eval()
 if mode=='mg': model.encoder.half(); model.register_parameter('precision_anchor',torch.nn.Parameter(torch.ones(1),requires_grad=False))
 model.cuda()
else:
 from depth_anything_3.api import DepthAnything3
 model=DepthAnything3.from_pretrained(str(root/('weights/depth-anything/DA3-'+('LARGE' if mode[-1]=='l' else 'GIANT')+'-1.1'))).eval()
 if mode=='dg':
  from torch.utils._pytree import tree_map
  model.model.backbone.bfloat16()
  model.model.backbone.register_forward_hook(lambda m,i,o:tree_map(lambda x:x.float() if isinstance(x,torch.Tensor) and x.dtype==torch.bfloat16 else x,o))
 model.cuda()


for idx,ids in enumerate(jobs):
 t=time.time()
 torch.cuda.reset_peak_memory_stats()
 out=args.out/f'{mode}{size}_{idx:02d}.npz'
 if out.exists():raise FileExistsError(out)
 with torch.inference_mode():
  if mode[0]=='m':
   x=torch.tensor(np.array(Image.open(path(ids[0])).convert('RGB')),device='cuda').permute(2,0,1).float()/255
   o=model.infer(x,num_tokens=int(size),refine_steps=args.steps,return_per_step=True,use_fp16=True)
   data={k:v.float().cpu().numpy() for k,v in o.items() if isinstance(v,torch.Tensor) and k not in ('points_per_step',)}
   if isinstance(o.get('depth_per_step'),list): data['steps']=torch.stack(o['depth_per_step']).float().cpu().numpy()
   del o,x
  else:
   o=model.inference([path(i) for i in ids],process_res=int(size))
   data={k:v for k,v in vars(o).items() if isinstance(v,np.ndarray)}
   del o

 meta=dict(inputs=[path(i) for i in ids],model=mode,size=size,steps=args.steps if mode.startswith('m') else None,seconds=round(time.time()-t,2),peak_MiB=round(torch.cuda.max_memory_allocated()/2**20))
 with out.open('xb') as f:np.savez(f,**data,metadata=json.dumps(meta))
 print(out,json.dumps(meta))

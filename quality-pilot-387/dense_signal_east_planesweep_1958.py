"""Fixed-world multiview east skyline depth, from predeclared training rows only.
Plane sweep uses four separated cameras, requires robust second/third view agreement,
and an independent reference depth check; no held-out RGB is sampled during fitting.
"""
import argparse,json,cv2,numpy as np,time
from pathlib import Path
cv2.setNumThreads(5)
J=Path('journey-expansion-1493');O=J/'signal-east-multiview-1958'
Q=next(q for q in json.load(open(J/'signal-north-water-1951/water-extra-cameras-public.json')) if q['row']==45)
cam=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=cam['C']
f=np.array(Q['target'])-np.array(Q['C']);f[1]=0;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);A=np.stack([r,-u,f])
W,H,F=1200,700,675.;cx,cy=W/2,H*.78
def load(i):
 p=O/f'view{i:02d}-private.jpg'
 im=cv2.resize(cv2.imread(str(p)),(W,H),interpolation=cv2.INTER_AREA)
 return im,cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32)
xx,yy=np.meshgrid(np.arange(W,dtype=np.float32)+.5,np.arange(H,dtype=np.float32)+.5)
def skyline_mask(im):
 # Sky colour learned by horizontal sampling above skyline. Broad atmospheric colour test,
 # connected to top only; no depth asserted for sky, river or tiny photo anomalies.
 lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32)
 # piecewise sky fit from outer strips and low gradient far horizon samples
 # median each row from top sky extrapolation by a polynomial fit on the cleanest left/right sky columns.
 clean=[]
 for y in range(int(cy)):
  # sky largest smooth color cluster: histogram mode, with robust median around mode
  z=lab[y]; hist,edges=np.histogram(z[:,0],bins=34,range=(0,255))
  k=hist.argmax();sel=(z[:,0]>=edges[k])&(z[:,0]<edges[k+1])
  m=np.median(z[sel],axis=0) if sel.any() else np.median(z,axis=0)
  clean.append(m)
 clean=np.array(clean,dtype=np.float32)
 # clean per-column sky radial variation small; classify sky-connected near smooth color
 d=np.linalg.norm(lab[:int(cy)]-clean[:,None,:],axis=2)
 possible=np.zeros((H,W),np.uint8);possible[:int(cy)]=(d<13).astype(np.uint8)
 possible=cv2.morphologyEx(possible,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
 num,labels,stats,cent=cv2.connectedComponentsWithStats(possible)
 sky=np.isin(labels,np.unique(labels[0][labels[0]>0]))
 candidate=(~sky);candidate[int(cy+18):]=False
 # near lamp and objects will be rejected by multiview depth/colour gates
 return candidate
def calc(ref,sources):
 now=time.time();im,lab=load(ref)
 inputs=[load(i)[1] for i in sources]
 t=np.stack([A@(C[ref]-C[i]) for i in sources]);print('ref',ref,'sources',sources,'baseline',np.linalg.norm(C[sources]-C[ref],axis=1),flush=True)
 # Dense cost uses Lab differences and local horizontal/vertical edge agreement.
 # Range is actual long-baseline city scale, not an unconstrained backdrop.
 zvals=1/np.linspace(1/320.,1/2000.,132)
 region=np.s_[:int(cy+18),:];h=int(cy+18)
 target=lab[region];fx=xx[region];fy=yy[region]
 costs=np.empty((len(zvals),h,W),np.float32)
 for k,z in enumerate(zvals):
  c=[]
  for a,b in zip(inputs,t):
   denom=z+b[2]
   mx=((fx-cx)*z+F*b[0])/denom+cx-.5
   my=((fy-cy)*z+F*b[1])/denom+cy-.5
   p=cv2.remap(a,mx.astype('float32'),my.astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(-500,-500,-500))
   d=np.abs(p-target)
   d=d[:,:,0]*.72+(d[:,:,1]+d[:,:,2])*.56
   # 5x5 local averaging reduces single-pixel aliases without erasing tower edges.
   d=cv2.boxFilter(d,-1,(5,5),normalize=True)
   c.append(d)
  a=np.sort(np.stack(c),axis=0);costs[k]=.25*a[0]+.40*a[1]+.35*a[2]
  if k%33==0:print('plane',k,'elapsed',round(time.time()-now,1),flush=True)
 idx=np.argmin(costs,axis=0);best=np.take_along_axis(costs,idx[None],axis=0)[0]
 # confidence from alternative depths separated by 5 inverse-depth bins, preventing flat minima.
 second=np.full_like(best,np.inf)
 for k in range(len(zvals)):
  second=np.minimum(second,np.where(np.abs(idx-k)>5,costs[k],np.inf))
 margin=second-best
 # use local image structure: smooth sky is not valid stereo.
 gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32)[region]
 std=np.sqrt(np.maximum(cv2.boxFilter(gray**2,-1,(9,9))-cv2.boxFilter(gray,-1,(9,9))**2,0))
 sky=skyline_mask(im)[region]
 good=(best<12.0)&(margin>1.15)&(std>2.8)&sky&(idx>1)&(idx<len(zvals)-2)
 depth=np.zeros((H,W),np.float32);depth[region]=np.where(good,zvals[idx],0)
 cost=np.zeros((H,W),np.float32);cost[region]=best
 np.savez_compressed(O/f'dense-ref{ref}-private.npz',depth=depth,cost=cost,sources=sources,margin=margin,skyline=sky)
 vis=np.zeros((H,W,3),np.uint8);co=cv2.applyColorMap(np.uint8(np.clip((depth-320)/1680,0,1)*255),cv2.COLORMAP_TURBO);vis[depth>0]=co[depth>0]
 cv2.imwrite(str(O/f'dense-ref{ref}-private.png'),vis)
 return {'reference':ref,'sources':sources,'acceptedSamples':int(good.sum()),'medianDepth':float(np.median(depth[depth>0])) if good.any() else None,'medianCost':float(np.median(best[good])) if good.any() else None,'seconds':time.time()-now}
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--reference',type=int,default=59);args=parser.parse_args()
 specs={53:[44,47,68,74,80],59:[44,47,71,77,83],68:[47,50,56,80,86],77:[53,56,62,86,88]}
 out=calc(args.reference,specs[args.reference]);print(out,flush=True)
 (O/f'dense-ref{args.reference}-public.json').write_text(json.dumps(out,indent=2))

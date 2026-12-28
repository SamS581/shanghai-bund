"""Evaluate source-color reprojection across whole independently withheld
panoramas. Compare fixed shared supported positions for hidden ground plane,
existing visible graded deck and training-estimated plane. No fitting here."""
import json,numpy as np,warnings
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,distance_transform_edt
from scipy.interpolate import RegularGridInterpolator
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;D=json.load(open(R/'south-native-pavement-atlas-private.json'));P=json.load(open(R/'south-deck-training-plane-sweep-fit-private.json'));Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,rot=Q['C'],Q['R'];cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));center=np.asarray(D['center']);F=np.asarray(D['forward']);U=np.asarray(D['side']);plane=np.asarray(D['plane']);off=np.asarray(P['offsetPlane']);rows=P['trainingRows'];reserve=[86,88];step=.07;xs=np.arange(D['startAlong']+.5*step,D['startAlong']+D['length'],step);ys=np.arange(-D['width']/2+.5*step,D['width']/2,step);X,Y=np.meshgrid(xs,ys);XY=center+X[...,None]*F+Y[...,None]*U;Z0=(XY-center)@plane[:2]+plane[2]
QH=np.load(R/'south-native-visible-deck-height-private.npz');Z=QH['height'];vis=QH['visible'];inds=distance_transform_edt(~vis,return_distances=False,return_indices=True);filled=Z[tuple(inds)];V=RegularGridInterpolator((QH['y'],QH['x']),filled)(np.stack([Y,X],-1));fields={'hidden':Z0,'visible':V,'estimate':Z0+X*off[0]+Y*off[1]+off[2]}
# Load sequentially to bound CPU memory; use identical original images.
def sample(i,z):
 W=np.stack([XY[...,0],z,-XY[...,1]],-1);ray=W-C[i];dist=np.linalg.norm(ray,axis=-1);ray/=np.maximum(dist[...,None],1e-8);l=ray@rot[i];theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg").convert('RGB')).astype(np.float32)/255;h,w=im.shape[:2];x=(theta/(2*np.pi)+.5)*w-.5;y=np.clip((.5-e/np.pi)*h-.5,0,h-1);p=np.stack([map_coordinates(im[:,:,k],[y,x],order=1,mode='wrap')for k in range(3)],-1);v=p.mean(-1);chrom=p.max(-1)-p.min(-1);valid=(ray[...,1]<-.12)&(dist<34)&(dist>2.5)&(chrom<.22)&(v>.15)&(v<.87);return np.where(valid[...,None],p,np.nan)
M={};H={}
for k,z in fields.items():
 A=np.stack([sample(i,z)for i in rows])
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(A,axis=0);de=np.sqrt(np.nanmean((A-med)**2,-1));good=(np.sum(np.isfinite(de)&(de<.065),axis=0)>=3)
 M[k]=(med,good);H[k]={i:sample(i,z)for i in reserve};print(k,'training supported',int(good.sum()),flush=True)
out=[]
for i in reserve:
 common=np.ones(Z0.shape,bool)
 for k,(med,good) in M.items():common&=good&np.isfinite(H[k][i]).all(-1)
 o={'row':i,'sharedPositions':int(common.sum())}
 for k,(med,good) in M.items():
  A=H[k][i];o[k]=dict(meanRGBError=float(np.mean(abs(med[common]-A[common]))),medianRGBError=float(np.median(np.mean(abs(med[common]-A[common]),-1))))
 out.append(o); print(o,flush=True)
(R/'south-deck-plane-independent-reprojection-private.json').write_text(json.dumps(out,indent=2))

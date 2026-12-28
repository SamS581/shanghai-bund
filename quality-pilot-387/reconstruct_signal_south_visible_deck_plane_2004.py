"""Training-only multi-view plane-sweep actual ground reconstruction diagnostic.
Samples original panoramas in their calibrated geometry; retains only local
neutral, photometrically agreeing and textured points with 3+ camera support.
No reserved panorama is used to estimate geometry or surface appearance."""
import json,numpy as np,warnings
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent
D=json.load(open(R/'south-native-pavement-atlas-private.json'));Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,rot=Q['C'],Q['R'];cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));center=np.asarray(D['center']);F=np.asarray(D['forward']);U=np.asarray(D['side']);plane=np.asarray(D['plane']);rows=[74,78,80,82,84,85,87] # reserve rows86/88 excluded
# Use a calibrated 7 cm ground grid and compare alternative elevations.
step=.07;xs=np.arange(D['startAlong']+.5*step,D['startAlong']+D['length'],step);ys=np.arange(-D['width']/2+.5*step,D['width']/2,step);X,Y=np.meshgrid(xs,ys);XY=center+X[...,None]*F+Y[...,None]*U;Z0=(XY-center)@plane[:2]+plane[2];W=np.zeros((*Z0.shape,3));W[...,:2]=XY
imgs={i:np.asarray(Image.open(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg").convert('RGB')).astype(np.float32)/255 for i in rows};offsets=np.linspace(-.30,.75,22);score=[];counts=[];contrast=[];cv=[]
def sample(i):
 W0=W[...,[0,2,1]]*[1,1,-1];ray=W0-C[i];dist=np.linalg.norm(ray,axis=-1);ray/=np.maximum(dist[...,None],1e-8);l=ray@rot[i];theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));im=imgs[i];h,w=im.shape[:2];x=(theta/(2*np.pi)+.5)*w-.5;y=np.clip((.5-e/np.pi)*h-.5,0,h-1);p=np.stack([map_coordinates(im[:,:,k],[y,x],order=1,mode='wrap')for k in range(3)],-1);v=p.mean(-1);chrom=p.max(-1)-p.min(-1);valid=(ray[...,1]<-.12)&(dist<34)&(dist>2.5)&(chrom<.22)&(v>.15)&(v<.87);return np.where(valid[...,None],p,np.nan)
for dz in offsets:
 W[...,2]=Z0+dz;A=np.stack([sample(i)for i in rows]);v=A.mean(-1);valid=np.isfinite(v)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(v,axis=0);de=abs(v-med);n=np.sum(np.isfinite(de)&(de<.065),axis=0);err=np.nanmedian(de,axis=0)
 # World-plan local gradients (cross-band and joint cues): normalize local
 # exposure differences, insist on consistent edge sign for 3+ views.
 gx=(v[:,:,2:]-v[:,:,:-2])*.5;gy=(v[:,2:,:]-v[:,:-2,:])*.5;gx=np.pad(gx,((0,0),(0,0),(1,1)),constant_values=np.nan);gy=np.pad(gy,((0,0),(1,1),(0,0)),constant_values=np.nan)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');mx=np.nanmedian(gx,axis=0);my=np.nanmedian(gy,axis=0);mag=np.sqrt(mx**2+my**2);dg=np.sqrt((gx-mx)**2+(gy-my)**2);ge=np.nanmedian(dg,axis=0);agree=np.sum(np.isfinite(dg)&(dg<.025)&((gx*mx+gy*my)>0),axis=0)
 # Penalize missing support, prefer agreement at real textured features.
 good=(n>=3)&(agree>=3)&(mag>.013)&np.isfinite(err)&np.isfinite(ge);s=np.where(good,(err+.02)/(mag+.025)+ge/(mag+.025)+.1*(7-n),np.inf)
 score.append(s.astype(np.float32));counts.append(n.astype(np.int8));contrast.append(mag.astype(np.float32));cv.append(med.astype(np.float32));print('offset',round(float(dz),3),'supported textured points',int(good.sum()),'mean agreeing RGB deviation',float(np.nanmedian(err[good])) if np.any(good) else None,flush=True)
S=np.stack(score);best=np.argmin(S,axis=0);lowest=np.min(S,axis=0);second=np.min(np.where(abs(np.arange(len(offsets))[:,None,None]-best[None])>=3,S,np.inf),axis=0);chosen=offsets[best];conf=np.divide(second-lowest,np.maximum(lowest,.15),out=np.zeros_like(lowest),where=np.isfinite(second)&np.isfinite(lowest));valid=np.isfinite(lowest)&(conf>.35)&(best>0)&(best<len(offsets)-1);print('confident textured support',int(valid.sum()),flush=True)
np.savez_compressed(R/'south-deck-training-plane-sweep-private.npz',x=xs,y=ys,offsets=offsets,score=S,bestOffset=chosen,valid=valid,confidence=conf,baseHeight=Z0)
# Robust local surface plane correction only if points spread across plan.
if valid.sum()>30:
 x=X[valid];y=Y[valid];z=chosen[valid];w=np.clip(conf[valid],.35,3.);AA=np.c_[x,y,np.ones(len(x))];rng=np.random.default_rng(42);bestfit=None
 for _ in range(350):
  k=rng.choice(len(x),3,replace=False);P=np.linalg.lstsq(AA[k],z[k],rcond=None)[0]
  if max(abs(P[:2]))>.06:continue
  res=abs(AA@P-z);inl=res<.10;sc=float(w[inl].sum())
  if bestfit is None or sc>bestfit[0]:bestfit=(sc,inl)
 if bestfit:
  inl=bestfit[1];fit=np.linalg.lstsq(AA[inl]*w[inl,None]**.5,z[inl]*w[inl]**.5,rcond=None)[0];res=np.abs(AA[inl]@fit-z[inl]);span=np.ptp(np.c_[x[inl],y[inl]],axis=0);o=dict(trainingRows=rows,gridStepM=step,confidentPoints=int(valid.sum()),inlierCount=int(inl.sum()),inlierFraction=float(inl.mean()),offsetPlane=fit.tolist(),medianResidualM=float(np.median(res)),planSpanM=span.tolist(),limits='Photometric plane-sweep estimate, not surveyed floor; further source-ray and reserved testing required.')
  (R/'south-deck-training-plane-sweep-fit-private.json').write_text(json.dumps(o,indent=2));print(o,flush=True)

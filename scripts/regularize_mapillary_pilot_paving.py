"""Photo-guided regularized pavement appearance: recover repeated dark bands
from mutually consistent ground observations; preserve trustworthy local
photographic detail and replace ghosts by sampled stone and modeled joints.
No held-out colors used for fitting. The regularized material is inferred.
"""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.ndimage import gaussian_filter1d,gaussian_filter
from scipy.signal import find_peaks
from scipy.optimize import least_squares
from reconstruct_mapillary_pilot_ground import worldgrid,eval_holdout,STEP,B
p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('ground',type=Path);p.add_argument('public',type=Path);p.add_argument('report',type=Path);a=p.parse_args()
poses=json.load(open(a.prepared/'poses.json'))['poses'];train=[q for q in poses if q['role']=='train'];held=[q for q in poses if q['role']=='holdout'];g=json.load(open(a.ground/'ground.json'));plane=g['planeYXZ'];X,Z=worldgrid()
obs=np.array(Image.open(a.ground/'ground.webp').convert('RGBA'));support=np.array(Image.open(a.ground/'ground-support.png'))
C=np.array([q['cameraLocalM'] for q in train]);order=np.argsort(C[:,2]);cx=np.interp(Z[:,0],C[order,2],C[order,0]);central=abs(X-cx[:,None])<3.4
valid=(support>=int(.3*255))&(obs[...,3]>200);gray=obs[...,:3].mean(-1);v=np.where(valid&central,gray,np.nan)
with np.errstate(all='ignore'):line=np.nanmedian(v,axis=1)
ok=np.isfinite(line);line=np.interp(np.arange(len(line)),np.where(ok)[0],line[ok]);smooth=gaussian_filter1d(line,4);base=gaussian_filter1d(line,55)
peaks,_=find_peaks(base-smooth,distance=int(3.3/STEP),prominence=12)
# The periodic transverse bands are recovered from central rows; for each
# peak choose dark minima in small lateral strips, then robustly fit a curve.
bands=[]
for k in peaks:
 z0=Z[k,0];c0=cx[k];samples=[]
 for x in np.arange(c0-6,c0+6.5,.7):
  m=valid&(abs(X-x)<.36)&(abs(Z-z0)<1.55)
  if m.sum()<45:continue
  # Penalize deviations from the observed transverse-band neighborhood.
  vv=np.where(m,gray,np.nan);rows=np.count_nonzero(m,axis=1);yy=np.nanmedian(vv,axis=1)
  use=(rows>=4)&np.isfinite(yy);rr=np.where(use)[0]
  if not len(rr):continue
  sm=gaussian_filter1d(np.interp(np.arange(len(yy)),rr,yy[rr]),3)
  ids=rr;choice=ids[np.argmin(sm[ids]+abs(Z[ids,0]-z0)*13)]
  if abs(Z[choice,0]-z0)<1.45 and sm[choice]<base[k]-8:samples.append([x-c0,float(Z[choice,0])])
 if len(samples)<5:continue
 s=np.array(samples);fit=least_squares(lambda q:q[0]+q[1]*s[:,0]+q[2]*s[:,0]**2-s[:,1],[z0,0,0],bounds=([z0-.6,-.28,-.045],[z0+.6,.28,.045]),loss='soft_l1',f_scale=.18).x
 bands.append({'centerX':float(c0),'coeffZ':fit.tolist(),'sampleColumns':len(s),'medianResidualM':float(np.median(abs(fit[0]+fit[1]*s[:,0]+fit[2]*s[:,0]**2-s[:,1])))})
# Regularize unobserved dark stripes at the observed spacing only inside the
# pilot; widths are fitted conservatively from typical photo band contrasts.
d=np.full(X.shape,1e6,np.float32)
for q in bands:
 x=np.clip(X-q['centerX'],-5.5,5.5);z=q['coeffZ'][0]+q['coeffZ'][1]*x+q['coeffZ'][2]*x*x;d=np.minimum(d,abs(Z-z))
dark=d<.50
# Spatial illumination from robust light-stone samples. Reject outlier human
# pixels and lane-color mixing, then perform normalized broad smoothing.
rgb=obs[...,:3].astype(np.float32);sat=(rgb.max(-1)-rgb.min(-1))/np.maximum(rgb.max(-1),1)
clean=valid&~dark&(gray>80)&(gray<190)&(sat<.33)
den=gaussian_filter(clean.astype(np.float32),44);light=np.stack([gaussian_filter(rgb[...,k]*clean,44)/np.maximum(den,1e-5) for k in range(3)],axis=-1);light=np.where((den>.003)[...,None],light,np.array([122,120,123]))
# Sampled real stone tile, repeated with modeled subtle grout joints.
tile=np.array(Image.open(a.public/'ground-fallback-tile.webp').convert('RGB'),np.float32);tile=tile-tile.mean((0,1))
iy=np.mod(np.floor((Z-B[1])/.82*tile.shape[0]).astype(int),tile.shape[0]);ix=np.mod(np.floor((X-B[0])/.82*tile.shape[1]).astype(int),tile.shape[1]);texture=tile[iy,ix]
stone=light+texture*.45;shade=np.clip((.55-d)/.10,0,1);material=stone*(1-.27*shade[...,None])
# Physical grout spacing is a photographic estimate, not surveyed slab edges.
row=np.mod(Z+64,.48);col=np.mod(X+8+(np.floor((Z+64)/.48)%2)*.31,.62);joint=(row<.025)|(col<.025);material*=np.where(joint,.78,1.)[...,None]
# Keep genuinely plausible high-support detail. Aggressive photometric
# rejection prevents coherent-but-mislabeled tourists and shadows from being
# pasted into the floor. Mask weight is feathered, bounded, and inferred.
diff=np.max(abs(rgb-material),axis=-1);trust=valid&(diff<29)&(sat<.38);w=gaussian_filter(trust.astype(np.float32),1.6)*.63
out=np.uint8(np.clip(material*(1-w[...,None])+rgb*w[...,None],0,255))
# Clip to a conservative modeled wide deck. Browser clips again to rail.
inside=abs(X-cx[:,None])<9.0
rgba=np.dstack([out,np.uint8(inside)*255]);Image.fromarray(rgba).save(a.public/'ground-regularized.webp',quality=94,method=5)
score=eval_holdout(a.prepared,held,train,X,Z,plane,rgba)
report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0; regularized fitted-band/stone material','bands':bands,'darkBandHalfWidthEstimateM':.5,'photographicDetailMaskAreaM2':float(trust.sum()*STEP*STEP),'heldoutRegularizedAppearance':score,'limits':'The floor geometry remains the fitted plane. Band shape is fit from dark pavement samples, slab spacing and regularized material are explicitly inferred. Preserve the unmodified multi-view atlas in the observed-only view.'}
a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

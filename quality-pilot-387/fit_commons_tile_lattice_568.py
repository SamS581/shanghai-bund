"""Fit rectangular slab repeat dimensions from two rectified CC0 source
photos independently. Both pictures are closely spaced exposures at same
station; do not count them as geographic or fully independent holdouts.
Metric pitch depends on assumed 1.6m camera height."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter,gaussian_filter1d
cv2.setNumThreads(1);p=Path('quality-pilot-387/commons-day-568')
rows=[]
for name in ['sample1','sample2']:
 q=json.load(open(p/(name+'-report.json')));A=np.asarray(Image.open(p/(name+'-orthophoto.png')));H,W=A.shape[:2];u0,v0,_,_=q['boundsUV'];Y,X=np.indices((H,W));U=u0+(X+.5)*.01;Z=v0+(Y+.5)*.01
 mask=A[:,:,3]>200;gray=np.mean(A[:,:,:3],2)/255.;local=gaussian_filter(gray*mask,8)/np.maximum(gaussian_filter(mask.astype(float),8),1e-8)
 # Exclude dark band, band boundaries, and any invalid pixels.
 light=local>.53;mask=cv2.erode((mask&light).astype('u1'),np.ones((17,17),'u1'))>0
 smooth=gaussian_filter(gray*mask,2.5)/np.maximum(gaussian_filter(mask.astype(float),2.5),1e-8);sig=np.clip(smooth-gray,-.12,.18)
 ids=np.flatnonzero(mask.ravel());rng=np.random.default_rng(568);ids=rng.choice(ids,min(140000,len(ids)),replace=False);x=U.ravel()[ids];z=Z.ravel()[ids];s=sig.ravel()[ids];train=((np.floor(x/1.7)+np.floor(z/1.7))%3)!=1
 def fit(values,samples,pitches,periodic_offset=None):
  best=None
  for pitch in pitches:
   q=values/pitch
   if periodic_offset is not None:q=q+periodic_offset
   k=np.minimum(79,((q%1)*80).astype(int));c=np.bincount(k[train],minlength=80);r=np.bincount(k[train],weights=samples[train],minlength=80)/np.maximum(c,1);w=gaussian_filter1d(r,1.,mode='wrap');i=int(np.argmax(w));score=float(w[i]-np.median(w))
   if best is None or score>best[0]:best=(score,float(pitch),(i+.5)/80)
  _,pitch,phase=best;d=np.abs((values/pitch+(0 if periodic_offset is None else periodic_offset)-phase+.5)%1-.5)*pitch
  v0=(d<.025)&~train;v1=(d>.075)&~train
  val=float(samples[v0].mean()-samples[v1].mean()) if v0.sum() and v1.sum() else 0.
  return {'pitchM':pitch,'phase':phase,'trainingContrast':best[0],'reservedSpatialContrast':val,'reservedLinePixels':int(v0.sum())}
 a=fit(x,s,np.arange(.8,1.61,.005))
 # Determine whether transverse seams align or alternate half-pitch between columns.
 parity=np.floor(x/a['pitchM']-a['phase']+.01).astype(int)%2
 variants=[fit(z,s,np.arange(.37,.91,.005),off*parity) | {'alternateColumnPhase':off} for off in [0.,.25,.5,.75]]
 b=max(variants,key=lambda v:v['trainingContrast'])
 rows.append({'sample':name,'samples':len(ids),'u':a,'v':b,'allOffsetTrials':variants})
rep={'samples':rows,'limits':'Estimated repeat geometry from camera-height-scaled rectification; light-stone areas only, whole-photo holdouts not used.'};(p/'tile-lattice-568-report.json').write_text(json.dumps(rep,indent=2));print(rep)

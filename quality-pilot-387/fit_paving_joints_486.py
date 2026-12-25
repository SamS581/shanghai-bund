"""Training-only metric grout-line candidate fit from native multi-view paving
atlases. Two orthogonal line families aligned to independently fitted stripe
orientation; reserve alternating 2m spatial patches for validation. No new
texture generated from reserved whole-camera photos."""
import json,numpy as np,cv2,math
from PIL import Image
from pathlib import Path
from scipy.ndimage import gaussian_filter,gaussian_filter1d
p=Path('quality-pilot-387');assets=Path('release382/Full-scene');m=json.load(open(assets/'scene-manifest.json'));patterns={q['tile']:q for q in json.load(open(p/'paving-patterns.json'))['tiles']};patches=list(m['nativePavingDetail'])
for t in ['08','09']:
 q=json.load(open(p/'ground-detail-414'/f'{t}-report.json'));patches.append({'tile':'tile-'+t,'file':str((p/'ground-detail-414'/f'{t}-paving-15mm-sharp.png').resolve()),'boundsXZ':q['boundsXZ']})
rng=np.random.default_rng(486);out=[]
for q in patches:
 path=Path(q['file']);path=path if path.is_absolute() else assets/path;A=np.asarray(Image.open(path).convert('RGBA'));h,w=A.shape[:2];x0,z0,x1,z1=q['boundsXZ'];X,Z=np.meshgrid(x0+(np.arange(w)+.5)/w*(x1-x0),z0+(np.arange(h)+.5)/h*(z1-z0));valid=A[:,:,3]>200;valid=cv2.erode(valid.astype('u1'),np.ones((7,7),'u1'))>0;gray=A[:,:,:3].mean(2)/255.;sm=gaussian_filter(gray*valid,4)/np.maximum(gaussian_filter(valid.astype('f4'),4),1e-5);signal=np.clip(sm-gray,-.12,.12)
 r=patterns[q['tile']];theta=math.atan(r['slopeDzDx']);co,si=math.cos(theta),math.sin(theta);U=co*X+si*Z;V=-si*X+co*Z;macro=((Z-r['slopeDzDx']*X)/r['pitchM']-r['phaseCenter']+.5)%1.;valid&=(np.abs(abs(macro-.5)-r['bandWidthFraction']*.5)>.035)
 ids=np.flatnonzero(valid.ravel());ids=rng.choice(ids,min(95000,len(ids)),replace=False);sig=signal.ravel()[ids];u=U.ravel()[ids];v=V.ravel()[ids];t=((np.floor(u/2)+np.floor(v/2))%4)!=1
 fits=[]
 for axis,z in [('u',u),('v',v)]:
  best=None;B=60
  for pitch in np.arange(.40,1.51,.0125):
   phase=(z[t]/pitch)%1.;i=np.minimum(B-1,(phase*B).astype(int));cnt=np.bincount(i,minlength=B);sum0=np.bincount(i,weights=sig[t],minlength=B);wave=sum0/np.maximum(cnt,1);smooth=gaussian_filter1d(wave,1.,mode='wrap');k=int(np.argmax(smooth));strength=float(smooth[k]-np.median(smooth))
   if best is None or strength>best[0]:best=(strength,float(pitch),(k+.5)/B)
  strength,pitch,phase=best;dist=np.abs((z/pitch-phase+.5)%1.-.5)*pitch;ti=(dist<.025)&t;to=(dist>.06)&t;vi=(dist<.025)&~t;vo=(dist>.06)&~t
  train=float(sig[ti].mean()-sig[to].mean());test=float(sig[vi].mean()-sig[vo].mean());accept=bool(train>.0015 and test>.0008 and test>train*.23 and vi.sum()>150)
  fits.append({'axis':axis,'pitchM':pitch,'phase':phase,'trainingDarkLineContrast':train,'reservedSpatialDarkLineContrast':test,'reservedLinePixels':int(vi.sum()),'accepted':accept})
 out.append({'tile':q['tile'],'boundsXZ':q['boundsXZ'],'orientationRadians':theta,'fits':fits,'samples':len(ids)})
rep={'tiles':out,'acceptedLineFamilies':sum(f['accepted'] for q in out for f in q['fits']),'limits':'Training-only native photographic ortho maps; independent spatial patch check not independent camera validation. Normal/grout depth estimated only; use actual reserved camera renders before selection.'};(p/'paving-joints-486-fit.json').write_text(json.dumps(rep,indent=2));print(rep)

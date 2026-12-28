"""Appearance check of estimated distant lantern row against 2025
training photograph and the independent 2026 visual lamp-row reference.
No claim of survey-grade 3D position; failed strict two-ray matching noted."""
from pathlib import Path
from PIL import Image
import numpy as np,json
from scipy.ndimage import label,center_of_mass
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');P=R/'heritage-night-public-references';D=json.load(open(P/'distant-lamp-ground-audit-private.json'));T=json.load(open(P/'distant-lamp-triangulated-private.json'))
def image(p,w,h):return np.array(Image.open(p).convert('RGB').resize((w,h)),np.float32)/255
def bright(im,box):
 x,y,x1,y1=box;region=im[y:y1,x:x1];mask=(region.min(-1)>.55)&(region.max(-1)-region.min(-1)<.27);L,n=label(mask);rows=[]
 for i in range(1,n+1):
  size=(L==i).sum()
  if not 1<=size<=90:continue
  yy,xx=center_of_mass(mask,L,i);rows.append([xx+x,yy+y])
 return np.asarray(rows).reshape(-1,2)
def nearest(obs,p):
 if not len(p):return np.full(len(obs),999.)
 return np.linalg.norm(obs[:,None,:]-p[None,:,:],axis=-1).min(1)
def summarize(obs,prior,candidate):
 a=nearest(obs,prior);b=nearest(obs,candidate)
 return dict(observed=len(obs),priorBrightComponents=len(prior),candidateBrightComponents=len(candidate),priorWithin6px=int((a<=6).sum()),candidateWithin6px=int((b<=6).sum()),priorMedianCappedPx=float(np.median(np.minimum(a,30))),candidateMedianCappedPx=float(np.median(np.minimum(b,30))))
before=image(R/'heritage-independent-2025-prior-actual-private.png',1100,733);after=image(R/'distant-scenic-lamps-2025-lamps-actual-private.png',1100,733);obs=np.array([q['observation2025'][:2]for q in D['accepted']]);box=(340,490,700,520);out={'2025Source':summarize(obs,bright(before,box),bright(after,box))}
p=R/'distant-scenic-lamps-2026-lamps-actual-private.png'
if p.exists():
 before=image(R/'heritage-contemporary-integrated-actual-private.png',1100,480);after=image(p,1100,480);obs=np.array([q[:2]for q in T['observations2026']]);obs=obs[(obs[:,0]>225)&(obs[:,0]<650)];box=(220,325,660,357);out['2026Independent']=summarize(obs,bright(before,box),bright(after,box))
print(json.dumps(out,indent=2));(P/'distant-lamp-appearance-comparison-private.json').write_text(json.dumps(out,indent=2))

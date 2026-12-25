"""Fit actual repeating pavement line families from the new de-illuminated
native training detail maps, not previous blurry atlases or heldout photos.
Spatial blocks reserved from lattice fit. Use physically bounded shader later."""
import json,numpy as np,cv2,math
from scipy.ndimage import gaussian_filter,gaussian_filter1d
from PIL import Image
from pathlib import Path
cv2.setNumThreads(1);p=Path('quality-pilot-387');patterns={r['tile']:r for r in json.load(open(p/'paving-patterns.json'))['tiles']};rng=np.random.default_rng(562);out=[]
for tile in ['tile-07','tile-11']:
 d=p/f'intrinsic-paving-556-{tile}';r=json.load(open(d/'report.json'));A=np.asarray(Image.open(d/'intrinsic-detail.png'));H,W=A.shape[:2];x0,z0,x1,z1=r['boundsXZ'];X,Z=np.meshgrid(x0+(np.arange(W)+.5)*r['texelM'],z0+(np.arange(H)+.5)*r['texelM']);valid=A[:,:,3]>200;valid=cv2.erode(valid.astype('u1'),np.ones((7,7),'u1'))>0;gray=A[:,:,0].astype('f4')/127.5
 # Ridge signal from locally dark fine structure, not broad stripe edges.
 blurred=gaussian_filter(gray*valid,3)/np.maximum(gaussian_filter(valid.astype('f4'),3),1.e-5);signal=np.clip(blurred-gray,-.25,.25)
 r0=patterns[tile];theta0=math.atan(r0['slopeDzDx']);macro=((Z-r0['slopeDzDx']*X)/r0['pitchM']-r0['phaseCenter']+.5)%1.;valid&=(np.abs(abs(macro-.5)-r0['bandWidthFraction']*.5)>.05)
 ids=np.flatnonzero(valid.ravel());ids=rng.choice(ids,min(150000,len(ids)),replace=False);x=X.ravel()[ids];z=Z.ravel()[ids];sig=signal.ravel()[ids];t=((np.floor(x/2)+np.floor(z/2))%4)!=1
 best=None
 for theta in np.arange(theta0-.12,theta0+.121,.015):
  co,si=math.cos(theta),math.sin(theta);U=co*x+si*z;V=-si*x+co*z;fits=[]
  for axis,v in [('u',U),('v',V)]:
   # Bin the observed contrast by metric coordinate at 1cm. This makes
   # periodic phase search independent of sample count.
   lo=np.floor(v[t].min()*100)/100.;idx=np.clip(((v[t]-lo)*100).astype(int),0,None);num=idx.max()+1;cnt=np.bincount(idx,minlength=num);tot=np.bincount(idx,weights=sig[t],minlength=num);coord=lo+(np.arange(num)+.5)*.01;pick=None
   for pitch in np.arange(.42,1.61,.005):
    bb=np.minimum(79,((coord/pitch)%1*80).astype(int));wave=np.bincount(bb,weights=tot,minlength=80)/np.maximum(np.bincount(bb,weights=cnt,minlength=80),1);w=gaussian_filter1d(wave,1.,mode='wrap');k=int(np.argmax(w));score=float(w[k]-np.median(w))
    if pick is None or score>pick[0]:pick=(score,float(pitch),(k+.5)/80)
   score,pitch,phase=pick;delta=np.abs((v/pitch-phase+.5)%1-.5)*pitch;ti=(delta<.025)&t;to=(delta>.07)&t;vi=(delta<.025)&~t;vo=(delta>.07)&~t
   tr=float(sig[ti].mean()-sig[to].mean());va=float(sig[vi].mean()-sig[vo].mean());fits.append({'axis':axis,'pitchM':pitch,'phase':phase,'trainRidgeContrast':tr,'reservedSpatialRidgeContrast':va,'reservedLinePixels':int(vi.sum()),'accepted':bool(tr>.006 and va>.004 and va>tr*.25 and vi.sum()>180)})
  score=sum(f['trainRidgeContrast'] for f in fits)
  if best is None or score>best[0]:best=(score,float(theta),fits)
 rep={'tile':tile,'boundsXZ':r['boundsXZ'],'orientationRadians':best[1],'fits':best[2],'samples':int(len(ids))};out.append(rep);print(rep,flush=True)
(p/'native-joints-562-report.json').write_text(json.dumps({'tiles':out,'limits':'New native normalized multi-view training detail; orientation and lattice fitted using training spatial patches only; reserve spatial blocks for contrast. Actual camera validation required.'},indent=2))

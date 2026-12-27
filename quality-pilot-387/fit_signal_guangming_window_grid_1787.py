"""Recover repeat locations directly from corroborated fixed shaft appearance."""
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from PIL import Image
import numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-guangming-shaft-atlas-1786';a=json.load(open(D/'shaft-atlas-public.json'));out={'limits':'Dark-intensity peaks in training-only rectified fixed surfaces; openings physically modeled, exact recess depth and glass material estimated. No holdout appearance.','walls':[]}
for q in a['walls']:
 rgb=np.asarray(Image.open(D/q['texturePrivateFile']),float)/255;gray=rgb[:,:,:3].mean(2);m=rgb[:,:,3]>.5;dark=np.where(m,np.maximum(.52-gray,0),0);H,W=gray.shape
 x=dark[40:H-100].sum(0)/np.maximum(m[40:H-100].sum(0),1);y=dark[:,5:W-5].sum(1)/np.maximum(m[:,5:W-5].sum(1),1)
 xp,_=find_peaks(gaussian_filter1d(x,1.2),distance=12,prominence=.009);yp,_=find_peaks(gaussian_filter1d(y,1.3),distance=18,prominence=.009)
 # Preserve two distinct row runs with the visible gap around the mechanical level. Add only extrapolated edge rows when corroborated by visible periodicity.
 yp=yp[(yp>12)&(yp<H-10)];xp=xp[(xp>4)&(xp<W-4)]
 vals={'edge':q['edge'],'observedColumnCentersU':((xp+.5)/W).tolist(),'observedRowCentersY':(100.2-(yp+.5)/H*74.7).tolist(),'atlasSizeWH':[W,H],'estimatedWindowWidthM':.95,'estimatedWindowHeightM':1.48}
 if q['edge']==[2,3]:
  # narrow chamfer includes an independently visible central vertical series; not detected by strong darkness threshold.
  vals['estimatedSupplementalColumnU']=[.36];vals['estimatedWindowWidthM']=.58
 out['walls'].append(vals);print(vals['edge'],len(xp),len(yp))
(D/'shaft-window-grid-public.json').write_text(json.dumps(out,indent=2))

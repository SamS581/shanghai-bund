"""Reject large, bright sky-colored components incorrectly classified as
building near the upper facade boundary. Preserve small illuminated
window details. Training atlas only, no holdout optimization."""
import json,numpy as np
from PIL import Image
from scipy.ndimage import label,binary_dilation
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');out=[]
for j in (0,1):
 p=R/f'original-corridor-third-west-facade-{j}-mask-private.png';m=np.asarray(Image.open(p),float)/255;a=np.asarray(Image.open(R/f'original-corridor-third-west-facade-{j}-atlas-private.jpg'),float)/255;lum=a.mean(2);lab,n=label((lum>.75)&(m>.3));count=np.bincount(lab.ravel());reject=[]
 for k in np.flatnonzero(count>130):
  if k==0:continue
  yy,xx=np.where(lab==k)
  if yy.min()<.32*m.shape[0] and yy.mean()<.46*m.shape[0]:reject.append(k)
 bad=binary_dilation(np.isin(lab,reject),iterations=1) if reject else np.zeros_like(m,bool);old=int((m>.3).sum());m[bad]=0;new=int((m>.3).sum());Image.fromarray(np.uint8(m*255)).save(R/f'original-corridor-third-west-facade-{j}-sky-filtered-mask-private.png')
 out.append(dict(plane=j,removedSkyLikeTexels=old-new,retainedSupportedTexels=new,limits='Large bright connected upper facade regions rejected; low-confidence holes remain transparent. No exact sky segmentation claimed.'))
(R/'original-corridor-third-west-facade-sky-filter-metrics-private.json').write_text(json.dumps(out,indent=2));print(out)

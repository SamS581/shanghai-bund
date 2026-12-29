"""Split native facade atlas into two bounded textures and reject obvious
bright sky-colored false-positive pixels from building segmentation."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import binary_opening, label
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');P=json.load(open(R/'original-corridor-west-joined-relief-textured-private.json'));a=np.asarray(Image.open(R/'original-corridor-west-joined-relief-atlas-private.jpg').convert('RGB')).astype(float)/255;m=np.asarray(Image.open(R/'original-corridor-west-joined-relief-mask-private.png').convert('L')).astype(float)/255
sky=(a[...,0]>.82)&(a[...,1]>.77)&(a[...,2]>.63)&(a[...,0]>a[...,2]+.06);m[sky]=0
# Keep large connected source-supported surfaces, discard isolated fragments.
k,n=label(m>.3);count=np.bincount(k.ravel());small=(count<35);small[0]=True;m[small[k]]=0
rows,cols=m.shape;tiles=[]
for i,(l,r) in enumerate(((0,cols//2),(cols//2,cols))):
 img=np.uint8(np.clip(a[:,l:r]*255,0,255));mask=np.uint8(np.clip(m[:,l:r]*255,0,255));Image.fromarray(img).save(R/f'original-corridor-west-joined-relief-tile-{i}-private.jpg',quality=96,subsampling=0);Image.fromarray(mask).save(R/f'original-corridor-west-joined-relief-tile-{i}-mask-private.png');lo,hi=P['along'];tiles.append(dict(tile=i,along=[lo+(hi-lo)*l/cols,lo+(hi-lo)*r/cols],pixels=[r-l,rows],supportedPixels=int((mask>77).sum())))
P.update(tiles=tiles,cleanedSupportedPixels=int((m>.3).sum()),cleanedSupportedFraction=float((m>.3).mean()),limits=P['limits']+' Removed bright yellow sky false-positive pixels and tiny unsupported islands; cropped source atlas into two native-resolution tiles.')
(R/'original-corridor-west-joined-relief-tiles-private.json').write_text(json.dumps(P,indent=2));print('cleaned supported',P['cleanedSupportedPixels'],P['cleanedSupportedFraction'],tiles,flush=True)

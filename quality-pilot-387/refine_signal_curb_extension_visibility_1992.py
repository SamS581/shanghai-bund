"""Conservative 4x atlas refinement; high-res source projection, coarse exact
ray visibility interpolated only within fully supported neighborhoods.
Does not invent per-texel measured geometry."""
import cv2,numpy as np,json
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';q=np.load(O/'curb-extension-visibility-native-private.npz');H,W=q['gridX'].shape;s=4
u,v=np.meshgrid(np.arange((W-1)*s+1,dtype=np.float32)/s,np.arange((H-1)*s+1,dtype=np.float32)/s)
def rem(a):return cv2.remap(a.astype(np.float32),u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
x=q['gridX'][0,0]+u*float(q['spacing']);z=q['gridZ'][0,0]+v*float(q['spacing'])
g=q['materialKind']>0;kind=(rem(g)>.999).astype(np.uint8);y=rem(np.nan_to_num(q['actualHeight'],nan=-8.))
# all four coarse ground samples must be supported and height variation small
hh=q['actualHeight'];d=np.nan_to_num(hh,nan=-8.);spread=cv2.dilate(d.astype(np.float32),np.ones((3,3),np.uint8))-cv2.erode(d.astype(np.float32),np.ones((3,3),np.uint8));kind[rem(spread)>.23]=0
vis=np.array([[ (rem(vv)>.999)&(kind>0) for vv in row]for row in q['visibility']])
np.savez_compressed(O/'curb-extension-visibility-refined-private.npz',gridX=x,gridZ=z,actualHeight=y,materialKind=kind,alternateHeight=q['alternateHeight'],visibility=vis,rows=q['rows'],spacing=float(q['spacing'])/s,refinement=s)
print('refined grid',x.shape,'stable cells',int(kind.sum()),'visibility',vis.sum(axis=(2,3)),flush=True)

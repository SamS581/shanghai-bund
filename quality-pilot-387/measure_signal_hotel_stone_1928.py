"""Training-only measured masonry color / window support from rectified native photo.
No source pixel on public output, no independent views involved. Color is observed dusk sRGB,
not calibrated diffuse reflectance. Estimate robust interval for PBR albedo.
"""
from pathlib import Path
import numpy as np,json
from PIL import Image
from scipy.ndimage import binary_erosion
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-hotel-renderable-shell-1928';O.mkdir(exist_ok=True)
R=json.load(open(J/'signal-hotel-window-relief-1923/hotel-relief-plan-public.json'))
a=np.asarray(Image.open(J/'signal-hotel-sharp-atlas-1921/hotel-sharp-native-atlas-private.png').convert('RGBA'))/255.
H,W=a.shape[:2];u0,u1,y0,y1=R['atlasUVBounds'];U,Y=np.meshgrid(u0+(np.arange(W)+.5)/W*(u1-u0),y1-(np.arange(H)+.5)/H*(y1-y0))
windows=np.zeros(U.shape,bool);surround=np.zeros_like(windows);well=[]
for u in R['columnU']:
 for y in R['rowY']:
  mask=(abs(U-u)<R['windowWidthM']/2)&(abs(Y-y)<R['windowHeightM']/2)
  windows|=mask;surround|=(abs(U-u)<R['windowWidthM']/2+.5)&(abs(Y-y)<R['windowHeightM']/2+.5)
  well.append({'u':u,'y':y,'nativeEligibleFraction':float((a[:,:,3][mask]>.4).mean())})
q=(a[:,:,3]>.4);q=binary_erosion(q,iterations=1)
local=(U>R['localPanelBoundsU'][0])&(U<R['localPanelBoundsU'][1])&(Y>R['localPanelBoundsY'][0])&(Y<R['localPanelBoundsY'][1])
masonry=q&~surround&local
glass=q&windows&local
# Source camera white balance and dusk illumination confound material; observed RGB bounds only.
assert masonry.sum()>100
def percent(mask):
 return {'eligibleTexels':int(mask.sum()),'sRGB10_50_90':np.percentile(a[:,:,:3][mask],[10,50,90],axis=0).tolist()}
report={'limits':'Rectified local primary training photograph, alpha gated by multiview agreement. Measured dusk sRGB, not intrinsic PBR diffuse reflectance; window coverage incomplete. Physical depth and glass/stone details require actual rendered validation.','masonry':percent(masonry),'windowImage':percent(glass),'bays':well}
(O/'hotel-masonry-color-public.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

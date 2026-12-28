"""Align the CC BY-SA 4.0 Siyuwj upper façade crop to the existing physical
window/column bays using explicitly marked corresponding frontal landmarks.
This is a piecewise rectification of observed texture, not new detail.
https://commons.wikimedia.org/wiki/File:The_Bund_at_night,_2019-10-17_12.jpg"""
from PIL import Image
import numpy as np,json
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import map_coordinates
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967/heritage-night-public-references');im=np.asarray(Image.open(R/'asia-upper-night-rectified.png').convert('RGB')).astype(np.float32)/255
# Physical orthographic render and source crop correspondence, normalized
# from the same 1024 x 234 diagnostic. Approximate, not measured 3D points.
xT=[0,48,128,225,305,340,448,470,571,599,727,827,924,1024];xS=[0,48,159,253,322,350,460,482,586,612,729,827,925,1024]
yT=[0,20,53,104,123,143,199,234];yS=[0,26,60,109,134,152,208,234]
H,W=im.shape[:2];x=np.arange(W)*1024/W;y=np.arange(H)*234/H;u=PchipInterpolator(xT,xS)(x)*W/1024;v=PchipInterpolator(yT,yS)(y)*H/234;U,V=np.meshgrid(u,v);tex=np.stack([map_coordinates(im[:,:,c],[V,U],order=1,mode='nearest')for c in range(3)],-1)
Image.fromarray(np.uint8(np.round(np.clip(tex,0,1)*255))).save(R/'asia-upper-night-registered.png')
(R/'asia-upper-license-and-registration.json').write_text(json.dumps(dict(author='Siyuwj',license='CC BY-SA 4.0',source='https://commons.wikimedia.org/wiki/File:The_Bund_at_night,_2019-10-17_12.jpg',changes='Rectified observed upper frontage and piecewise landmark alignment to visible geometric bays; no added detail.',targetX=xT,sourceX=xS,targetY=yT,sourceY=yS),indent=2))

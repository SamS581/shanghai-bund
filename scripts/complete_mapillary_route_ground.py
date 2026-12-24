"""Appearance-only pavement completion from the observed shared atlas and
a photograph-sampled repeating stone material. Measured atlas remains separate."""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import distance_transform_edt
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('ground',type=Path);p.add_argument('tile',type=Path);p.add_argument('out',type=Path);p.add_argument('report',type=Path);a=p.parse_args()
g=json.load(open(a.ground/'ground.json'));im=np.array(Image.open(a.ground/'ground.webp').convert('RGBA'));tile=np.array(Image.open(a.tile).convert('RGB'));rgb=im[...,:3].astype(np.float32);valid=im[...,3]>200
# A nearest measured color field (low frequency only) preserves the changing
# stone illumination without extending people-shaped high-frequency artifacts.
dist,ix=distance_transform_edt(~valid,return_indices=True);nearest=rgb[tuple(ix)];illum=cv2.GaussianBlur(nearest,(0,0),9)
bx,bz,*_=g['boundsXZ'];tex=g['texelM'];H,W=valid.shape
X,Z=np.meshgrid(bx+(np.arange(W,dtype=np.float32)+.5)*tex,bz+(np.arange(H,dtype=np.float32)+.5)*tex)
u=(X/2.5*tile.shape[1]).astype(np.float32);v=(Z/2.5*tile.shape[0]).astype(np.float32);repeat=cv2.remap(tile,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype(np.float32)
texture=repeat/np.maximum(tile.reshape(-1,3).mean(0),10)
inferred=np.clip(illum*texture,0,255)
inside=distance_transform_edt(valid);weight=np.clip(inside/5.,0,1)[...,None];weight=weight*weight*(3-2*weight)
display=np.uint8(np.clip(rgb*weight+inferred*(1-weight),0,255))
Image.fromarray(display).save(a.out,quality=92,method=6)
report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0; observed atlas and prior photo-sampled stone tile','observedAreaM2':g['observedAreaM2'],'fullRasterAreaM2':float(H*W*tex*tex),'textureFeatherWidthM':5*tex,'limits':'Display-only low-frequency nearest-color and repeating stone fill. No missing measured texture or geometry claimed. Original measured atlas is preserved and displayed in measured-only mode.'}
a.report.write_text(json.dumps(report,indent=2)+'\n')

"""Perspective-rectify CC0 Suicasmo 2025 façades and mask foreground obstructions."""
import sys
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageOps
root=Path(sys.argv[1])
def load(n,grid):
 im=np.array(ImageOps.exif_transpose(Image.open(root/f'{n:02d}.jpg')).convert('RGB'));h,w=im.shape[:2];return im,np.array([w/grid[0],h/grid[1]])
def front(n,grid,quad,dest,size,outline,name,obstructions=(),mirror=False):
 rgb,scale=load(n,grid);w,h=size;src=np.float32(np.array(quad)*scale);dst=np.float32(dest);M=cv2.getPerspectiveTransform(src,dst)
 out=cv2.warpPerspective(rgb,M,(w,h),flags=cv2.INTER_CUBIC)
 base=np.zeros(rgb.shape[:2],np.uint8);cv2.fillPoly(base,[np.rint(np.array(outline)*scale).astype(np.int32)],255);mask=cv2.warpPerspective(base,M,(w,h),flags=cv2.INTER_NEAREST)
 occ=np.zeros(rgb.shape[:2],np.uint8)
 for ring in obstructions:cv2.fillPoly(occ,[np.rint(np.array(ring)*scale).astype(np.int32)],255)
 occ=cv2.warpPerspective(occ,M,(w,h),flags=cv2.INTER_NEAREST)
 if mirror:
  # Similar repeated facade bays permit a localized symmetric fill of
  # narrow external traffic poles, not invented replacement architecture.
  target=occ>0;src2=out[:,::-1].copy();good=(mask[:,::-1]>0)&(occ[:,::-1]==0)
  out[target&good]=src2[target&good];occ[target&good]=0
 if occ.any():out=cv2.inpaint(out,occ,4,cv2.INPAINT_TELEA)
 out[mask==0]=0
 Image.fromarray(np.dstack([out,mask])).save('public/facades/'+name,quality=91,method=6)
# No. 6: main eaves define a reliable rectangle; extend the warp above
# those eaves to retain the actual Gothic gables and pinnacles.
front(1,(720,480),[(121,176),(684,158),(692,420),(111,419)],[(0,445),(1599,445),(1599,1249),(0,1249)],(1600,1250),
 [(111,413),(121,160),(123,132),(127,110),(133,135),(143,154),(155,120),(166,97),(191,151),(218,151),(241,113),(254,95),(282,146),(293,145),(374,31),(431,140),(438,141),(445,84),(452,138),(474,139),(493,77),(515,137),(550,137),(567,140),(604,72),(636,138),(668,141),(674,95),(685,147),(693,413)],
 'no6-gothic-front.webp',[
 [(541,110),(565,112),(573,414),(548,414)],[(475,95),(508,85),(528,101),(522,113),(488,111),(480,160),(467,176),(465,157)],
 [(471,180),(488,180),(490,414),(477,414)],[(524,339),(576,339),(576,355),(524,355)]],True)
# No. 5: eastern waterfront façade; use the actual top cornice and
# street-level base as perspective constraints. Mask sky and foreground.
front(2,(413,620),[(56,242),(321,216),(337,578),(34,581)],[(0,294),(1049,294),(1049,1519),(0,1519)],(1050,1520),
 [(34,575),(54,245),(61,206),(101,181),(138,195),(142,187),(205,171),(245,153),(267,148),(305,142),(322,160),(323,215),(338,575)],
 'no5-nissin-front.webp')
# No. 3: the photograph is a NE-corner view. Unobstructed visible
# portions form independent east and north side textures; no sky or people.
front(3,(413,620),[(3,276),(164,190),(166,581),(0,580)],[(0,0),(1049,0),(1049,1049),(0,1049)],(1050,1050),
 [(0,278),(164,190),(166,579),(0,579)],'no3-union-east.webp')
front(3,(413,620),[(229,188),(409,270),(411,578),(237,580)],[(0,0),(1049,0),(1049,1049),(0,1049)],(1050,1050),
 [(229,188),(409,270),(411,576),(237,578)],'no3-union-north.webp')
# Corner tower and entrance are separate textured panels.
front(3,(413,620),[(165,189),(228,189),(237,581),(166,581)],[(0,0),(299,0),(299,1559),(0,1559)],(300,1560),
 [(165,190),(228,190),(237,579),(166,579)],'no3-union-corner.webp')

# Rectified No. 6 photo contains a diagonal streetlamp/traffic arm. Replace
# those localized pixels from the photograph's corresponding repeated
# architectural bay, and exclude the lowest visitor/planter strip.
p=Path('public/facades/no6-gothic-front.webp');im=np.array(Image.open(p).convert('RGBA'));src=im.copy();H,W=im.shape[:2]
for x0,x1,y0,y1 in [(1040,1145,95,1228),(1245,1310,450,1000)]:
 for x in range(x0,x1):
  sx=max(0,min(W-1,1510-x));good=(src[y0:y1,sx,3]>0)&(im[y0:y1,x,3]>0);im[y0:y1,x,:3][good]=src[y0:y1,sx,:3][good]
im[-36:,:,3]=0
Image.fromarray(im).save(p,quality=92,method=6)
for name in ['no5-nissin-front.webp','no3-union-east.webp','no3-union-north.webp','no3-union-corner.webp']:
 p=Path('public/facades')/name;im=np.array(Image.open(p).convert('RGBA'));n=int(im.shape[0]*.036);im[-n:,:,3]=0;Image.fromarray(im).save(p,quality=92,method=6)

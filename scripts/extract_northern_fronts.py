"""Rectified CC0 Northern Bund facades, foreground occlusion masks and localized mirrored fills."""
import sys
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageOps
root=Path(sys.argv[1]);dest=Path(sys.argv[2]);dest.mkdir(exist_ok=True,parents=True)
def front(n,grid,quad,target,size,outline,obstructions,name,mirror=True):
 rgb=np.array(ImageOps.exif_transpose(Image.open(root/f'{n:02d}.jpg')).convert('RGB'));h,w=rgb.shape[:2];scale=np.array([w/grid[0],h/grid[1]]);W,H=size
 M=cv2.getPerspectiveTransform(np.float32(np.array(quad)*scale),np.float32(target))
 out=cv2.warpPerspective(rgb,M,(W,H),flags=cv2.INTER_CUBIC)
 def mask_poly(polys):
  base=np.zeros(rgb.shape[:2],np.uint8)
  for p in polys:cv2.fillPoly(base,[np.rint(np.array(p)*scale).astype(np.int32)],255)
  return cv2.warpPerspective(base,M,(W,H),flags=cv2.INTER_NEAREST)
 mask=mask_poly([outline]);occ=mask_poly(obstructions)&mask
 if mirror:
  reflected=out[:,::-1].copy();good=(mask[:,::-1]>0)&(occ[:,::-1]==0)
  sel=(occ>0)&good;out[sel]=reflected[sel];occ[sel]=0
 if occ.any():out=cv2.inpaint(out,occ,5,cv2.INPAINT_TELEA)
 out[mask==0]=0;Image.fromarray(np.dstack((out,mask))).save(dest/name,quality=92,method=6)
# No. 27's river-side masonry plane, with visible corner return handled separately.
# Cornice/base give a rectified scale; upper stepped silhouette retained.
front(1,(1200,800),[(176,325),(1026,211),(1095,797),(104,766)],
 [(0,362),(1599,362),(1599,1099),(0,1099)],(1600,1100),
 [(104,759),(195,229),(252,214),(265,201),(400,180),(403,127),(477,106),(481,97),(573,78),(583,85),(661,73),(678,110),(749,99),(754,86),(871,75),(877,89),(978,70),(999,67),(1026,211),(1095,793)],
 [[(104,759),(133,551),(175,503),(185,365),(233,336),(217,282),(185,241),(165,213),(157,759)],
 [(784,410),(810,419),(837,590),(831,795),(782,795),(795,586)],
 [(170,740),(280,735),(372,756),(382,790),(170,790)],
 [(105,749),(1100,775),(1100,800),(100,800)]],
 'no27-east.webp')
# Corner parapet/side wall from the visible NE return. Restrict to its face.
front(1,(1200,800),[(1000,81),(1094,110),(1145,798),(1095,798)],
 [(0,0),(399,0),(399,1099),(0,1099)],(400,1100),
 [(1000,81),(1094,110),(1108,190),(1146,234),(1148,300),(1145,798),(1095,798)],[], 'no27-corner.webp',False)
# No. 26: main frontage and stepped roof; actual lamp and street kiosk masked.
front(2,(800,1200),[(91,373),(686,341),(747,1172),(41,1169)],
 [(0,361),(699,361),(699,1299),(0,1299)],(700,1300),
 [(41,1169),(91,373),(109,350),(132,175),(151,153),(272,137),(283,186),(489,173),(502,120),(623,112),(650,208),(669,232),(685,341),(747,1172)],
 [[(292,542),(339,547),(345,1200),(294,1200),(307,857),(287,822),(273,727),(306,717),(319,655)],
 [(35,1018),(83,1014),(77,1190),(35,1190)],
 [(730,1135),(800,1126),(800,1200),(740,1200)]],
 'no26-east.webp')
# Localize the remaining obstruction on No. 27 using the actual repeated
# stone bay and arches. Preserve the rest of the front unchanged.
p=dest/'no27-east.webp';im=np.array(Image.open(p).convert('RGBA'));src=im.copy()
def blend_patch(dst,source,feather=8):
 x0,y0,x1,y1=dst;sx,sy=source
 W=x1-x0;H=y1-y0;patch=src[sy:sy+H,sx:sx+W];yy,xx=np.indices((H,W));edge=np.minimum.reduce([xx+1,W-xx,yy+1,H-yy]);a=np.clip(edge/feather,0,1)[:,:,None]
 im[y0:y1,x0:x1,:3]=np.rint(im[y0:y1,x0:x1,:3]*(1-a)+patch[:,:,:3]*a)
blend_patch((1194,540,1272,800),(140,540))
blend_patch((1176,800,1280,1100),(996,800))
# Remove residual foliage at the far left from the matching far-right bay.
sel=(im[:,:,1]>im[:,:,0]*1.07)&(im[:,:,1]>im[:,:,2]*1.08)
sel[:,175:]=False;sel[:370]=False;sel[760:]=False
im[sel,:3]=src[:,::-1,:3][sel]
# Trim tiny sky strips around the upper roof and exclude the street/car strip.
blue=(im[:,:,2].astype(float)>im[:,:,0]*1.19)&(im[:,:,2]>im[:,:,1]*1.07);blue[250:]=False
# Only sky connected to already transparent background; do not remove blue window glass.
cc,labels=cv2.connectedComponents((blue|(im[:,:,3]==0)).astype(np.uint8));skyLabels=np.unique(labels[im[:,:,3]==0]);im[blue&np.isin(labels,skyLabels),3]=0;im[-29:,:,3]=0
Image.fromarray(im).save(p,quality=92,method=6)

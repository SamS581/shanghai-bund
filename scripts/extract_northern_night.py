"""Rectified actual night photographs for No. 27, with localized obscured base infill."""
import sys
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageOps
root=Path(sys.argv[1]);day=Path(sys.argv[2]);output=Path(sys.argv[3]);output.mkdir(exist_ok=True,parents=True)
def warp(n,grid,quad,target,size,outline):
 rgb=np.array(ImageOps.exif_transpose(Image.open(root/f'{n:02d}.jpg')).convert('RGB'));h,w=rgb.shape[:2];scale=np.array([w/grid[0],h/grid[1]]);W,H=size
 M=cv2.getPerspectiveTransform(np.float32(np.array(quad)*scale),np.float32(target));mask=np.zeros((h,w),np.uint8);cv2.fillPoly(mask,[np.rint(np.array(outline)*scale).astype(np.int32)],255)
 return cv2.warpPerspective(rgb,M,(W,H),flags=cv2.INTER_CUBIC),cv2.warpPerspective(mask,M,(W,H),flags=cv2.INTER_NEAREST),M,scale,(h,w)
# No. 27: mostly frontal November 2025 licensed night photo.
rgb,alpha,M,S,shape=warp(2,(900,643),[(111,262),(794,262),(804,597),(109,597)],[(0,395),(1599,395),(1599,1099),(0,1099)],(1600,1100),
 [(109,590),(114,161),(184,160),(185,150),(271,149),(275,157),(328,157),(333,105),(399,104),(403,94),(496,94),(500,105),(564,105),(574,157),(621,157),(628,149),(709,149),(717,159),(780,160),(794,262),(804,590)])
# The lowest strip has real passing pedestrians / vehicles; replace only those
# pixels using the prior CC0 daytime architectural surface, tinted for night.
d=np.array(Image.open(day/'no27-east.webp').convert('RGBA'));lit=np.clip(d[:,:,:3].astype(float)*np.array([.56,.43,.28]),0,255).astype(np.uint8)
oc=np.zeros(shape,np.uint8)
for r in [[(105,569),(900,568),(900,643),(0,643),(0,596)],[(137,350),(159,355),(187,500),(173,569),(155,569),(163,486)],[(168,488),(191,485),(194,554),(171,557)]]:
 cv2.fillPoly(oc,[np.rint(np.array(r)*S).astype(np.int32)],255)
oc=cv2.warpPerspective(oc,M,(1600,1100),flags=cv2.INTER_NEAREST)
# Feather the localized fill, leaving the actual warm lighting on all exposed masonry.
blend=cv2.GaussianBlur(oc,(13,13),3).astype(float)/255;rgb=np.rint(rgb*(1-blend[:,:,None])+lit*blend[:,:,None]).astype(np.uint8)
alpha[(oc>0)&(d[:,:,3]==0)]=0;rgb[alpha==0]=0
Image.fromarray(np.dstack((rgb,alpha))).save(output/'no27-night.webp',quality=93,method=6)
# No.26 is visible in the April 2026 river-side image. Use the observed
# upper wall lighting only; its tree-obscured lower arches retain a derived
# low-frequency warm illumination map applied to the daytime photograph.
rgb,alpha,M,S,shape=warp(1,(1536,669),[(1071,318),(1162,319),(1174,431),(1056,430)],[(0,354),(699,354),(699,1299),(0,1299)],(700,1300),
 [(1056,430),(1071,318),(1071,313),(1092,307),(1114,309),(1130,305),(1155,310),(1162,319),(1174,430)])
# The source may include tree silhouettes and perspective mismatch; isolate
# the gold-colored masonry as coarse lighting evidence, preserve high-resolution
# daytime facade features rather than enlarging this distant source.
d=np.array(Image.open(day/'no26-east.webp').convert('RGBA'));src=rgb.astype(float)/255
warm=(src[:,:,0]>src[:,:,2]*1.15)&(src[:,:,0]>.18)&(alpha>0)
Y=np.indices(warm.shape)[0]
value=(src[:,:,0]*.55+src[:,:,1]*.45)
weighted=cv2.GaussianBlur((value*warm).astype(np.float32),(0,0),35)
weights=cv2.GaussianBlur(warm.astype(np.float32),(0,0),35)
l=np.where(weights>.03,weighted/np.maximum(weights,.03),.46)
l=l*.65+.26
night=np.clip(d[:,:,:3].astype(float)*l[:,:,None]*np.array([1.18,.9,.57]),0,255).astype(np.uint8)
night[d[:,:,3]==0]=0
Image.fromarray(np.dstack((night,d[:,:,3]))).save(output/'no26-night.webp',quality=92,method=6)

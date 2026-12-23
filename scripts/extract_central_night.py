"""Photo-aligned historic night facades using 2025 CC0 Suicasmo captures."""
import sys
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageOps
from scipy.ndimage import distance_transform_edt
root=Path(sys.argv[1]);day=Path(sys.argv[2]);out=Path(sys.argv[3]);out.mkdir(exist_ok=True,parents=True)
def make(n,name,dayname,daygrid,srcpts,dstpts,outline,obstructions,prior=None):
 im=np.array(ImageOps.exif_transpose(Image.open(root/f'{n:02d}.jpg')).convert('RGB'));H,W=im.shape[:2]
 dayim=np.array(Image.open(day/(dayname+'.webp')).convert('RGBA'));h,w=dayim.shape[:2]
 S=np.array([W/1200,H/800]);D=np.array([w/daygrid[0],h/daygrid[1]])
 M=cv2.getPerspectiveTransform(np.float32(np.array(srcpts)*S),np.float32(np.array(dstpts)*D));src=cv2.warpPerspective(im,M,(w,h),flags=cv2.INTER_CUBIC)
 mask=np.zeros((H,W),np.uint8);cv2.fillPoly(mask,[np.rint(np.array(outline)*S).astype(np.int32)],255)
 for p in obstructions:cv2.fillPoly(mask,[np.rint(np.array(p)*S).astype(np.int32)],0)
 valid=cv2.warpPerspective(mask,M,(w,h),flags=cv2.INTER_NEAREST)&dayim[:,:,3]
 if prior:base=np.array(Image.open(day/(prior+'.webp')).convert('RGBA'))[:,:,:3].astype(float)
 else:
  # Fill unseen architecture from the actual daytime photo, with a
  # conservative gold tint. This is explicitly estimated illumination.
  dayrgb=dayim[:,:,:3].astype(np.float32)
  # Infer broad channel illumination from nearby observed masonry and
  # extend that field into unobserved architecture; preserve the daytime
  # high-frequency detail. This reduces obvious day/night mask seams.
  ok=(valid>0)&(dayrgb.mean(2)>32)&(src.mean(2)>18)
  if ok.any():
   _,nearest=distance_transform_edt(~ok,return_indices=True)
   ratio=np.clip((src.astype(float)+12)/(dayrgb+12),.12,2.2)
   for k in range(3):
    r=ratio[:,:,k];r[~ok]=r[tuple(nearest)][~ok];ratio[:,:,k]=cv2.GaussianBlur(r.astype(np.float32),(0,0),max(12,w*.04))
   base=np.clip(dayrgb*ratio,0,255)
  else:base=dayrgb*np.array([.91,.67,.36])
 # Feather only the joins; preserve photographed warm light patterns.
 dist=cv2.distanceTransform((valid>0).astype(np.uint8),cv2.DIST_L2,3)
 a=np.clip(dist/max(22,w*.055),0,1)[:,:,None]
 rgb=np.rint(src*a+base*(1-a)).clip(0,255).astype(np.uint8)
 rgb[dayim[:,:,3]==0]=0
 Image.fromarray(np.dstack((rgb,dayim[:,:,3]))).save(out/(name+'.webp'),quality=91,method=6)
 print(name,round(float((valid>0).sum()/max(1,(dayim[:,:,3]>0).sum())),3))
# Chartered Bank: large two-column frontage. The source is cut below the
# columns, so use the same daytime photo for the unobserved lowest storey.
make(1,'chartered-night','chartered-facade',(700,572),
 [(386,379),(1160,282),(392,475),(1157,410)],
 [(0,55),(699,65),(0,154),(699,154)],
 [(386,379),(566,251),(746,232),(950,225),(958,302),(1160,282),(1157,410),(1200,797),(380,797)],
 [[(844,524),(882,525),(898,797),(863,797)],[(817,500),(891,499),(914,560),(829,560)]])
# AIA (North China Daily News): oblique frontal wall, distinct illuminated
# sign and window rhythm; avoid projecting the near traffic sign or lamp.
make(1,'daily-news-night','daily-news-facade',(363,700),
 [(73,281),(369,231),(1,659),(306,645)],
 [(0,135),(362,135),(0,504),(362,504)],
 [(0,799),(0,659),(73,281),(107,165),(156,150),(167,104),(239,98),(250,142),(349,115),(354,82),(391,44),(430,85),(425,170),(369,231),(306,645),(290,799)],
 [[(0,376),(172,431),(175,531),(0,570)],[(63,80),(135,88),(135,158),(60,152)]])
# ICBC / Yokohama Specie Bank front. The sign and golden column shafts are
# directly observed; lower entrance partly falls below the source frame.
make(3,'yokohama-night','yokohama-facade',(560,700),
 [(96,97),(792,257),(55,698),(801,686)],
 [(0,104),(559,104),(0,540),(559,540)],
 [(55,798),(55,698),(96,97),(140,1),(722,169),(733,234),(792,257),(801,686),(820,798)],
 [[(344,446),(422,433),(433,494),(388,520),(379,798),(350,798),(351,500)]])
# Actual middle masonry illumination for No.26 replaces the previous coarse
# distant-image estimate wherever the closer photo directly shows the wall.
make(3,'no26-night-detail','no26-east',(377,700),
 [(833,385),(1125,390),(898,647),(1176,651)],
 [(0,190),(376,190),(0,480),(376,480)],
 [(779,798),(756,393),(807,326),(895,288),(996,302),(1057,310),(1125,390),(1176,651),(1200,798)],
 [[(1010,185),(1200,190),(1200,375),(1055,350),(1010,291)]],prior='no26-night')
# AIA roof pavilion at the near corner; use its photographed upper outline
# rather than leaving the rooftop projection untextured.
im=np.array(ImageOps.exif_transpose(Image.open(root/'01.jpg')).convert('RGB'));H,W=im.shape[:2];S=np.array([W/1200,H/800])
M=cv2.getPerspectiveTransform(np.float32(np.array([(350,70),(423,59),(430,119),(346,136)])*S),np.float32([(0,78),(319,78),(319,399),(0,399)]))
mask=np.zeros((H,W),np.uint8);ring=[(346,136),(350,86),(358,67),(362,52),(384,47),(408,42),(423,59),(430,119)]
cv2.fillPoly(mask,[np.rint(np.array(ring)*S).astype(np.int32)],255)
rgb=cv2.warpPerspective(im,M,(320,400),flags=cv2.INTER_CUBIC);alpha=cv2.warpPerspective(mask,M,(320,400),flags=cv2.INTER_NEAREST);rgb[alpha==0]=0
Image.fromarray(np.dstack((rgb,alpha))).save(out/'daily-news-pavilion-night.webp',quality=93,method=6)

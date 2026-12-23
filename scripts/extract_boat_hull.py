"""Perspective-crop actual night hull lighting from Ding Kezhong's CC BY-SA
4.0 photograph of Chuan Zhang 8. Mask city and water outside the vessel."""
import sys,cv2,numpy as np
from PIL import Image,ImageOps
from pathlib import Path
im=np.array(ImageOps.exif_transpose(Image.open(sys.argv[1])).convert('RGB'));h,w=im.shape[:2];S=np.array([w/768,h/512])
# Visible profile of the ship (stern high at left, bow right).
src=np.float32(np.array([(234,230),(602,230),(602,322),(234,322)])*S);dst=np.float32([(0,0),(1799,0),(1799,449),(0,449)]);M=cv2.getPerspectiveTransform(src,dst)
mask=np.zeros((h,w),np.uint8);ring=np.array([(235,231),(300,238),(318,247),(334,269),(345,277),(496,277),(503,264),(513,232),(558,230),(569,263),(600,268),(600,286),(584,306),(571,317),(261,321),(244,301)],np.float32)
cv2.fillPoly(mask,[np.rint(ring*S).astype(np.int32)],255)
rgb=cv2.warpPerspective(im,M,(1800,450),flags=cv2.INTER_CUBIC);a=cv2.warpPerspective(mask,M,(1800,450),flags=cv2.INTER_NEAREST);rgb[a==0]=0
Image.fromarray(np.dstack([rgb,a])).save(sys.argv[2],quality=92,method=6)

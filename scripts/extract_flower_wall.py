"""Rectify the lower Bund flower wall and pavement from the 2019 CC0 photograph.
Source: Balon Greyjoy, 20191112 HSBC Building Bund walkway-1.jpg."""
import sys,cv2,numpy as np
from PIL import Image
from pathlib import Path
src=cv2.imread(sys.argv[1]);h,w=src.shape[:2]
def crop(points,size,name):
 W,H=size;p=np.array(points,np.float32)*[w/768,h/512];q=np.float32([[0,0],[W-1,0],[W-1,H-1],[0,H-1]]);M=cv2.getPerspectiveTransform(p.astype('float32'),q);dst=cv2.warpPerspective(src,M,(W,H),flags=cv2.INTER_CUBIC);Image.fromarray(cv2.cvtColor(dst,cv2.COLOR_BGR2RGB)).save('public/materials/'+name,quality=92,method=6)
# unobstructed end of the actual flower wall (perspective crop, no visitors)
crop([(607,282),(765,248),(765,391),(607,363)],(1100,560),'bund-flower-wall-2019.webp')
# clean foreground lower plaza paving. Fit to visible stone joints.
crop([(270,418),(534,418),(628,504),(196,504)],(680,680),'bund-lower-paving-2019.webp')
# Actual flower cluster cutout, alpha derived from red/pink petals in the
# rectified sample. Used as tiny 3D foliage cards in front of the photo wall.
im=cv2.imread('public/materials/bund-flower-wall-2019.webp')
patch=im[244:374,790:920].copy();bb,gg,rr=cv2.split(patch.astype(np.float32))
a=np.uint8((rr>gg*1.28)&(rr>bb*.85)&(rr>55))*255
a=cv2.morphologyEx(a,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));a=cv2.GaussianBlur(a,(3,3),.5)
Image.fromarray(np.dstack([cv2.cvtColor(patch,cv2.COLOR_BGR2RGB),a])).save('public/materials/bund-flower-petal-card.webp',quality=92,method=6)

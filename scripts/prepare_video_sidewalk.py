"""Static material samples from licensed March 2026 video frame 029.
Actual compact cobbles and tactile grooves, perspective rectified."""
import cv2,numpy as np,sys
from PIL import Image
im=cv2.imread(sys.argv[1]);h,w=im.shape[:2]
for name,poly,size in [
 ('bund-sidewalk-cobbles',[(30,325),(99,325),(69,400),(7,400)],(384,384)),
 ('bund-sidewalk-tactile',[(190,292),(224,292),(203,427),(143,427)],(256,512))]:
 p=(np.float32(poly)*[w/768,h/432]).astype('float32');W,H=size
 mat=cv2.getPerspectiveTransform(p,np.float32([[0,0],[W-1,0],[W-1,H-1],[0,H-1]]))
 tex=cv2.warpPerspective(im,mat,(W,H),flags=cv2.INTER_CUBIC)
 Image.fromarray(cv2.cvtColor(tex,cv2.COLOR_BGR2RGB)).save('public/materials/'+name+'.webp',quality=93,method=6)

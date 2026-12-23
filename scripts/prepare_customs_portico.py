"""Rectify three clear entrance bays from licensed LOVE SHANGHAI video.
Input directory contains 1280x720 frames extracted at 2 fps from the
segment starting at the preceding keyframe around 00:58 of the video."""
from pathlib import Path
import cv2,numpy as np,sys,json,hashlib
from PIL import Image
root=Path(sys.argv[1]);out=Path('public/facades')
# Manually measured source quadrilaterals at 768x432 preview, avoiding all
# observed pedestrians and the creator watermark. Ordering TL,TR,BR,BL.
quads={
 'customs-gate-left':(19,[(122,65),(257,65),(245,379),(88,379)]),
 'customs-gate-center':(19,[(333,64),(508,61),(520,380),(337,378)]),
 'customs-gate-right':(17,[(566,63),(699,63),(742,382),(586,384)]),
 'customs-column-stone':(19,[(271,35),(315,35),(316,378),(257,378)]),
 # Actual granite paving between unobstructed pedestrians, four corner
 # selection follows the photographed tile perspective.
 'customs-sidewalk':(7,[(344,259),(463,259),(502,427),(329,427)])
}
for name,(idx,poly) in quads.items():
 path=root/f'{idx:03}.jpg';im=cv2.imread(str(path));h,w=im.shape[:2]
 p=np.array(poly,np.float32)*[w/768,h/432];p=p.astype(np.float32)
 if 'gate' in name:size=(360,700)
 elif 'column' in name:size=(192,840)
 else:size=(448,448)
 W,H=size;M=cv2.getPerspectiveTransform(p,np.float32([[0,0],[W-1,0],[W-1,H-1],[0,H-1]]))
 crop=cv2.warpPerspective(im,M,(W,H),flags=cv2.INTER_CUBIC)
 # Do not synthesize inscriptions or people. Small illumination adjustment only.
 img=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB));img.save(out/(name+'.webp'),quality=94,method=6)
 print(name,idx,hashlib.sha256((out/(name+'.webp')).read_bytes()).hexdigest())

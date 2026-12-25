"""Distance-to-validity feather of source water radiance only. Keep the
actual source RGB, suppress hard seams at semantic/occluder boundaries."""
from pathlib import Path
import numpy as np,cv2
from PIL import Image
p=Path('quality-pilot-387/skyline-local-519');cv2.setNumThreads(1)
for f in p.glob('*-water.png'):
 A=np.array(Image.open(f).convert('RGBA'));valid=A[...,3]>160;dist=cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,5);a=np.clip(dist/40,0,1)**.85;A[...,3]=np.uint8(a*255+.5);Image.fromarray(A).save(f.with_name(f.stem+'-feather.png'))

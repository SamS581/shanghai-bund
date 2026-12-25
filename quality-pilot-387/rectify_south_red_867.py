"""Rectify 2025 CC0 architectural source into a common facade coordinate
system. 2013 near-frontal photo used solely for geometrical controls;
opposite 2013 oblique reserved, no texture from this source. The native
street image's foreground masks exclude street signs and obstructions.
This is a physical reconstruction candidate, not a measured full scan."""
from pathlib import Path
import cv2,numpy as np,json
from PIL import Image,ImageDraw
cv2.setNumThreads(1)
d=Path('quality-pilot-387/south-red-facade-864')
f=d/'China Merchants Building, Shanghai 20250501.jpg'
im=np.asarray(Image.open(f).convert('RGB'))
# Correspondences marked in 1600-wide review images of the actual photos.
# Cornice corners and slab edge corners, not projected recessed windows.
src=np.array([[697,245],[1529,368],[648,726],[1531,748]],'f4')*im.shape[1]/1600
dst=np.array([[265,214],[1330,216],[266,659],[1336,661]],'f4')*2
H=cv2.getPerspectiveTransform(src,dst)
rect=cv2.warpPerspective(im,H,(3200,2134),flags=cv2.INTER_CUBIC)
# Material-specific crop sources in rectified coordinates. Each crop has
# clean material only, no copying of people, signs or sky.
# Raw rectified image used for inspection; separately crop details.
Image.fromarray(rect).save(d/'rectified-867-day.jpg',quality=96)
r={'primary':'Suicasmo 2025 CC0 frontal-oblique source, 5184x3456','geometricReference':'Legolas1024 2013 near-frontal source CC BY-SA 4.0','reserved':'opposite oblique Legolas1024 2013 photo, no fit or texture','sourcePx':src.tolist(),'targetPx':dst.tolist(),'H':H.tolist(),'rectifiedResolution':[3200,2134],'limits':'Manually matching facade outer-edge controls. Recessed windows not coplanar; only use dedicated texture crops on separate geometry.'}
(d/'rectified-867-public.json').write_text(json.dumps(r,indent=2))
small=Image.fromarray(rect).resize((1600,1067));g=ImageDraw.Draw(small)
for x in range(0,1600,100):g.line((x,0,x,1067),fill='#bababa');g.text((x+3,3),str(x),fill='red')
for y in range(0,1067,100):g.line((0,y,1600,y),fill='#bababa');g.text((3,y+3),str(y),fill='red')
small.save('/tmp/redrect867.jpg')

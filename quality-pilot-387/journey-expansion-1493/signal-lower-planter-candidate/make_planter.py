import crop_context as cc
from crop_context import *
cc.F=850
# Focus on known lower terrace bench / plaza tree pit near measured bin.
target=[191.,-5.5,546.8]
ids=[58,60,62,64,65,66,68,69,70,71,72]
def make():
 cv2.setNumThreads(1)
 for i in ids:
  im=crop(C[i],R[i],cam[i]['id'],target);im.save(O/f'bench-view-{i}-private.jpg',quality=94)
  dr=ImageDraw.Draw(im)
  for x in range(0,W,50):dr.line((x,0,x,H-1),fill=(45,75,55));dr.text((x+2,6),str(x),fill='white')
  for y in range(0,H,50):dr.line((0,y,W-1,y),fill=(45,75,55));dr.text((2,y+4),str(y),fill='white')
  dr.text((W//2,20),f'Capture {i}',fill='yellow');im.save(O/f'bench-overlay-{i}-private.jpg',quality=92)
if __name__=='__main__':make()

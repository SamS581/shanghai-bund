import crop_context as cc
from PIL import Image,ImageDraw
from pathlib import Path
import sys,json,numpy as np,cv2
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O.parent/'signal-plaza-paving-bands-candidate'))
from sweep_surface import *
O=Path(__file__).resolve().parent;cc.F=1400;cv2.setNumThreads(1)
# Initial approximate crop target based on adjacent distinct source roots, only to locate the actual bench in camera images.
# No dimensions/placement selected based on these estimates.
X={'BC':(13.5,[61,62,63,64,65,66,68,69]),'CD':(19.4,[59,60,61,62,63,64,65,66]),'DE':(25.1,[56,57,58,59,60,61,62,63,65]),'EF':(30.8,[54,55,56,57,58,59,60,61,62,63,65])}
out={}
for key,(s0,ids) in X.items():
 p=xyz(np.array([s0,-4.2]));p[1]+=.45;out[key]={'target':p.tolist(),'views':ids}
 m=Image.new('RGB',(520*4,400*((len(ids)+3)//4)))
 for j,i in enumerate(ids):
  im=cc.crop(cc.C[i],cc.R[i],cc.cam[i]['id'],p);im.save(O/f'bench-{key}-{i}-source-private.jpg',quality=92);qq=im.crop((280,160,800,560));dr=ImageDraw.Draw(qq)
  for x in range(280,800,20):dr.line((x-280,0,x-280,400),fill=(80,100,80));dr.text((x-280,5),str(x),fill='white')
  for y in range(160,560,20):dr.line((0,y-160,520,y-160),fill=(80,100,80));dr.text((0,y-160),str(y),fill='white')
  dr.text((245,18),f'{key}{i}',fill='yellow');qq.save(O/f'bench-{key}-{i}-detail-private.jpg',quality=92);m.paste(qq,((j%4)*520,(j//4)*400))
 m.save(O/f'bench-{key}-contact-private.jpg',quality=92)
(O/'bench-targets-private.json').write_text(json.dumps(out,indent=2))

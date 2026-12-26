import crop_context as cc
from PIL import Image,ImageDraw
from pathlib import Path
import json,numpy as np,cv2
cc.F=1400;cv2.setNumThreads(1)
O=cc.O;B=json.load(open(O/'bench-grade-fits-public.json'));TAR=json.load(open(O/'bench-targets-private.json'));poses=json.load(open(cc.P/'camera-registration-1505/journey-registered-poses-1505-private.json'))
res={'BC':[87,92],'CD':[87,92,97],'DE':[92,97],'EF':[92,97,102]}
for k,ids in res.items():
 tar=np.array(TAR[k]['target']);m=Image.new('RGB',(480*len(ids),300))
 q=np.array(B[k]['cornerXYZ'])
 for j,i in enumerate(ids):
  p=poses[i];assert p['role']=='appearance-reserve';c=np.array(p['candidateCameraLocalM']);r=np.array(p['rotationCameraToWorld']);im=cc.crop(c,r,p['id'],tar);im.save(O/f'bench-{k}-reserve-{i}-source-private.jpg',quality=93);dr=ImageDraw.Draw(im);pts=np.array([cc.project(c,x,tar)for x in q])
  dr.line([tuple(pts[l])for l in [0,1,5,3,4,2,0]],fill='lime',width=2)
  for l,(x,y)in enumerate(pts):dr.ellipse((x-3,y-3,x+3,y+3),outline='yellow',width=2);dr.text((x+4,y),str(l),fill='yellow')
  im.save(O/f'bench-{k}-reserve-{i}-overlay-private.jpg',quality=93)
  qq=im.crop((300,230,780,530));dr=ImageDraw.Draw(qq);dr.text((225,10),f'{k}-{i}',fill='yellow');m.paste(qq,(j*480,0))
 m.save(O/f'bench-{k}-reserve-contact-private.jpg')

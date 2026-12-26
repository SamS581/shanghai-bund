import crop_context as cc
from PIL import Image,ImageDraw
from pathlib import Path
import json,numpy as np,cv2
cc.F=1100;cv2.setNumThreads(1)
O=cc.O;Q=json.load(open(O/'tree-anchor-fits-public.json'));G=json.load(open(O/'five-young-tree-groups-geometry-v1-public.json'))['groups'];targets=json.load(open(O/'target-cameras-private.json'))['targets'];poses=json.load(open(cc.P/'camera-registration-1505/journey-registered-poses-1505-private.json'))
R={'B':[87,92],'C':[87,92,97],'D':[87,92,97],'E':[92,97,102],'F':[92,97,102]}
for k,ids in R.items():
 m=Image.new('RGB',(430*len(ids),550));tar=np.array(targets[k])
 for j,i in enumerate(ids):
  p=poses[i];c=np.array(p['candidateCameraLocalM']);r=np.array(p['rotationCameraToWorld']);im=cc.crop(c,r,p['id'],tar);im.save(O/f'{k}-reserve-{i}-source-private.jpg',quality=92);dr=ImageDraw.Draw(im)
  for color,key in [('orange','freeSourceRootXYZ'),('lime','renderGroundRootXYZ'),('cyan','tieXYZ')]:
   pt=cc.project(c,np.array(G[k][key]),tar);x,y=pt;dr.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2);dr.text((x+5,y),key,fill=color)
  # view bounding box of physical generated leaves (no source images embedded in geometry).
  leaf=np.load(O/'five-leaf-centers-private.npz')[k];f,rr,uu=cc.basis(c,tar);d=leaf-c;q=(d@f);good=q>.1;uv=np.stack([cc.F*(d[good]@rr)/q[good]+cc.W/2-.5,cc.H/2-cc.F*(d[good]@uu)/q[good]-.5],1)
  if len(uv): bb=uv.min(0),uv.max(0);dr.rectangle((tuple(bb[0]),tuple(bb[1])),outline='lime',width=1)
  # local crop around projected target
  im.save(O/f'{k}-reserve-{i}-overlay-private.jpg',quality=92)
  qq=im.crop((325,20,755,570));d0=ImageDraw.Draw(qq)
  for x in range(325,755,25):d0.line((x-325,0,x-325,550),fill=(80,100,80));d0.text((x-325,5),str(x),fill='white')
  for y in range(25,570,25):d0.line((0,y-20,430,y-20),fill=(80,100,80));d0.text((0,y-20),str(y),fill='white')
  d0.text((190,20),f'{k}-{i}',fill='yellow');m.paste(qq,(j*430,0))
 m.save(O/f'{k}-reserve-contact-private.jpg')

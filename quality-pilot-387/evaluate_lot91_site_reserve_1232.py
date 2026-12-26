"""Frozen alternate 1228/1229 profiles, three calibrated whole-photo
reserves. Approximate manual edge readings only; no fit to these images."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-mapillary-1214/lot91-1227');Q=json.load(open(p/'holdout-views-private.json'));O=np.array([[[360,418,350],[350,425,444],[350,430,480]],[[361,420,350],[353,429,440],[352,430,473]],[[378,429,347],[375,435,429],[375,436,467]]],float);theta=np.linspace(0,2*np.pi,64,endpoint=False)
def predict(a):
 out=[]
 for q in Q:
  z=[]
  for l in range(3):
   P=np.stack([a[0]+a[6+l]*np.cos(theta+a[2]),np.full(len(theta),a[3+l]),a[1]+a[6+l]*np.sin(theta+a[2])],1);r=(P-np.array(q['C']))@np.array(q['R']).T;H,W=q['shape'];u=r[:,:2]/r[:,2,None]*q['F']+[W/2,H/2];z.append([u[:,0].min(),u[:,0].max(),np.median(u[:,1])])
  out.append(z)
 return np.array(out)
res=[];grid=Image.new('RGB',(800*3,620*3),'#222');dr=ImageDraw.Draw(grid)
for i,n in enumerate([1228,1231]):
 a=np.array(json.load(open(p/f'profile-{n}-private.json'))['params']);pred=predict(a);e=np.abs(pred-O)
 res.append({'fit':n,'medianAbsPx':float(np.median(e)),'perView':[{'case':q['name'],'medianAbsPx':float(np.median(e[j])),'maxAbsPx':float(e[j].max())} for j,q in enumerate(Q)]})
 for j,q in enumerate(Q):
  im=Image.open(p/(q['name']+'-private.png'));g=ImageDraw.Draw(im)
  for l in range(3):
   x0,x1,y=O[j,l];a0,a1,ay=pred[j,l];g.line([(x0,y),(x1,y)],fill='white',width=2);g.line([(a0,ay),(a1,ay)],fill='lime',width=2)
  grid.paste(im,((i+1)*800,j*620));dr.text(((i+1)*800+3,j*620+603),q['name']+f' | fixed fit {n}',fill='white')
  if i==0:
   im=Image.open(p/(q['name']+'-private.png'));grid.paste(im,(0,j*620));dr.text((3,j*620+603),'whole-photo withheld source',fill='white')
(p/'profile-1232-reserve-public.json').write_text(json.dumps({'results':res,'limits':'Frozen construction-stage models from 1228/1229, approximate manual edge observations on three entire withheld panoramas, no fit. Geometry-only diagnostic; still need actual rendering and exact site/shape evidence.'},indent=2));grid.save(p/'profile-1232-reserve-proof-private.jpg',quality=92);print(res)

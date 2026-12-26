"""Illustrate 2020 independent building polygons, OSM scene footprints,
and actual stereo points. Source-only diagnostic; no holdout fitting."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-context-1016/white-panels-1199';D=json.load(open(d.parent/'actual-north-context-1029-private.json'));P=np.load(p/'north-city-native-1023/world-points-1023-private.npz')['points'];G=json.load(open(d/'globfp-subset-1208.geojson'))
def project(l):return np.asarray([(x-121.48613468)*95183.2 for x,y in l]),np.asarray([(31.23969986-y)*111324.7 for x,y in l])
ids=[25,90,101,110];im=Image.new('RGB',(1200,1200),'#17202a')
for j,i in enumerate(ids):
 v=np.asarray(D[i]['V']);c=v[:,[0,2]].mean(0);cx,cz=c;scale=2.2;W=H=600;box=(j%2*W,j//2*H);a=Image.new('RGB',(W,H),'#17202a');dr=ImageDraw.Draw(a)
 def to2(X,Z):return list(zip((X-cx)*scale+W/2,(Z-cz)*scale+H/2))
 for f in G['features']:
  g=f['geometry'];poly=[g['coordinates']] if g['type']=='Polygon' else g['coordinates'] if g['type']=='MultiPolygon' else []
  for r in poly:
   x,z=project(r[0]);xy=to2(x,z)
   if max(q[0] for q in xy)<0 or min(q[0] for q in xy)>W or max(q[1] for q in xy)<0 or min(q[1] for q in xy)>H:continue
   h=f['properties']['Height'];dr.polygon(xy,fill=(20,int(np.clip(55+h*1.5,0,230)),65),outline=(85,150,100));mx,mz=np.mean(xy,axis=0);dr.text((mx,mz),str(round(h)),fill='white')
 for k,g in enumerate(D):
  v0=np.array(g['V']);V=cv2.convexHull(v0[:,[0,2]].astype('f4')).reshape(-1,2);xy=to2(V[:,0],V[:,1])
  if max(q[0] for q in xy)<0 or min(q[0] for q in xy)>W or max(q[1] for q in xy)<0 or min(q[1] for q in xy)>H:continue
  dr.line(xy+[xy[0]],fill=(255,210,90) if k==i else (160,160,165),width=3 if k==i else 1);mx,mz=np.mean(xy,axis=0);dr.text((mx-10,mz-13),f'{k}:{v0[:,1].max():.0f}',fill='yellow' if k==i else 'white')
 for x,y,z in P:
  X=(x-cx)*scale+W/2;Z=(z-cz)*scale+H/2
  if 0<=X<W and 0<=Z<H:
   q=float(np.clip(y/180,0,1));color=(int(255*q),int(255*(1-q)),250);dr.ellipse((X-1.5,Z-1.5,X+1.5,Z+1.5),fill=color)
 dr.rectangle((0,0,W,40),fill='#17202a');dr.text((8,4),f'Target {i} | OSM scene outline index:height; green 2020 estimate',fill='white');dr.text((8,20),'Stereo points: green low, magenta high; north up; 2.2px/m',fill='white')
 im.paste(a,box)
im.save(d/'height-source-conflicts-1209-private.jpg',quality=94)

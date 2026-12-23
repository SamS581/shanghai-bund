"""Photo-informed, estimated low terrace studies inside mapped plaza islands.
The OSM rings do not establish elevation or feature classifications; this only
models a possible stair/planting arrangement based on the 2019 photograph.
"""
from shapely.geometry import Polygon,LineString,Point
from pathlib import Path
import json,math
from PIL import Image,ImageOps
import numpy as np,sys,hashlib
src=Path(sys.argv[1]);im=ImageOps.exif_transpose(Image.open(src)).convert('RGB')
s=im.width/1200
# Extract the broad unobstructed masonry front visible by the railing.
# Crop is a photographic surface sample, not a calibrated diffuse reflectance.
quad=[(49,591),(86,591),(81,648),(43,648)]
d=np.array([(0,0),(192,0),(192,288),(0,288)],float);p=np.array(quad)*s
A=[];b=[]
for (x,y),(u,v) in zip(d,p):A.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]]);b.extend([u,v])
c=np.linalg.solve(A,b);tex=im.transform((192,288),Image.Transform.PERSPECTIVE,c,Image.Resampling.BICUBIC)
tex=tex.crop((38,33,188,275)).resize((192,288),Image.Resampling.LANCZOS);tex.save('public/materials/bund-pier-photo.webp',quality=91,method=6)
source=json.loads(Path('data/promenade-osm.json').read_text())
# The northern long island and adjacent narrow features are interpreted as
# low planted terraces/stairs, not extruded buildings. No change to map data.
settings={'160033736':(4,.48,.16),'160033706':(3,.40,.15),'160033691':(2,.37,.15),'160033690':(2,.32,.14)}
out=[]
for h in source['holes']:
 if h['id'] not in settings:continue
 p=Polygon(h['ring']).buffer(0);n,run,rise=settings[h['id']];steps=[]
 for i in range(n):
  inner=p.buffer(-run*i,join_style=2)
  if inner.is_empty:break
  if inner.geom_type=='MultiPolygon':inner=max(inner.geoms,key=lambda a:a.area)
  steps.append({'height':round(rise*(i+1),3),'ring':[[round(x,3),round(y,3)] for x,y in list(inner.exterior.coords)[:-1]]})
 top=p.buffer(-run*(len(steps)-1)-.6,join_style=2)
 if top.geom_type=='MultiPolygon':top=max(top.geoms,key=lambda a:a.area)
 trees=[];hedges=[]
 if not top.is_empty:
  minx,minz,maxx,maxz=top.bounds
  for z in np.arange(minz+2,maxz-1,3.1):
   inter=top.intersection(LineString([(minx-1,z),(maxx+1,z)]))
   if inter.is_empty:continue
   if inter.geom_type=='MultiLineString':inter=max(inter.geoms,key=lambda a:a.length)
   if inter.geom_type!='LineString':continue
   aa,bb=inter.bounds[0],inter.bounds[2];x=(aa+bb)/2
   hedges.append([round(x,3),round(z,3),round(min(2.8,(bb-aa)*.75),3)])
   if (len(hedges)%4)==1 and bb-aa>2:trees.append([round(x,3),round(z,3)])
 out.append({'id':h['id'],'steps':steps,'trees':trees,'hedges':hedges})
meta={'source':'OSM pedestrian inner rings; Balon Greyjoy 20191112 Bund walkway-2, CC0 appearance reference','source_photo_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'warning':'Photo-informed illustrative low platforms, not a surveyed feature or elevation classification. Existing collision limits unchanged.','terraces':out}
Path('data/terrace-study.json').write_text(json.dumps(meta,indent=2)+'\n')
print([(a['id'],len(a['steps']),len(a['trees']),len(a['hedges'])) for a in out])

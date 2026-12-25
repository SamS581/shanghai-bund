"""Mapped Huangpu Park visual context beyond the playable route. Actual
OSM park and wood/grass polygons, training semantic votes for plausible
crown centers/heights. Land grade, paths and trees are estimated; no walking
extension or exact individual trees claimed."""
import json,xml.etree.ElementTree as ET,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent;d=p/'endpoint-surface-1052'/'north-park-1096';d.mkdir(exist_ok=True);root=ET.parse(p/'endpoint-map-1039/north-1039-public.osm').getroot();N={q.get('id'):[(float(q.get('lon'))-121.48613468143118)*95183.2,(31.239699856274573-float(q.get('lat')))*111324.7] for q in root.findall('node')};ids=['178411796','160033726','160033737','178564463','178564472','178564474','744515516','744515517','744515518','744515519'];rows=[]
for w in root.findall('way'):
 if w.get('id') not in ids:continue
 T={x.get('k'):x.get('v') for x in w.findall('tag')};P=np.array([N[x.get('ref')] for x in w.findall('nd') if x.get('ref') in N]);rows.append({'id':w.get('id'),'type':'park' if T.get('leisure')=='park' else 'wood' if T.get('natural')=='wood' else 'grass','xz':P.tolist()})
V=[q for q in json.load(open(p/'endpoint-native-1044/views-1044-private.json')) if q['role']=='train' and q['heading']=='north'];labels={q['name']:np.asarray(Image.open(p/'endpoint-native-1044'/(q['name']+'-labels-private.png'))) for q in V};rng=np.random.default_rng(1096);trees=[]
for q in rows:
 if q['type']!='wood':continue
 P=np.array(q['xz'],'f4');lo=P.min(0);hi=P.max(0)
 for x in np.arange(lo[0]+4,hi[0]-2,7.5):
  for z in np.arange(lo[1]+4,hi[1]-2,7.5):
   base=np.array([x,z])+rng.uniform(-1.45,1.45,2)
   if cv2.pointPolygonTest(P,tuple(map(float,base)),True)<2.:continue
   X=np.array([[base[0],h,base[1]] for h in np.arange(2.,19.,1.5)]);veg=np.zeros(len(X),int);sky=np.zeros(len(X),int);seen=np.zeros(len(X),int)
   for C in V:
    Y=(X-C['C'])@np.asarray(C['R']).T;uv=Y[:,:2]/np.maximum(Y[:,2,None],.001)*C['F']+[700,425];u=np.rint(uv[:,0]).astype(int);v=np.rint(uv[:,1]).astype(int);ok=(Y[:,2]>10)&(Y[:,2]<480)&(u>=0)&(u<1400)&(v>=0)&(v<850);lab=labels[C['name']][np.clip(v,0,849),np.clip(u,0,1399)];veg+=ok&(lab==8);sky+=ok&(lab==10);seen+=ok
   valid=(veg>=3)&(veg/np.maximum(seen,1)>=.60)&(sky<=1)
   if valid.sum()<2:continue
   loh=float(X[valid,1].min());hih=float(X[valid,1].max());h=float(np.clip(hih+1.3,5.5,18.));rad=float(rng.uniform(3.4,5.0));trees.append({'centerXZ':base.tolist(),'groundY':-1.65,'canopyBottomY':max(-.2,loh-1.1),'canopyTopY':h,'canopyRadiusM':rad,'eligibleViews':int(seen.max()),'supportViews':int(veg.max()),'woodWay':q['id']})
record={'polygons':rows,'inferredTrees':trees,'attribution':'© OpenStreetMap contributors ODbL 1.0 ways 178411796/744515516–744515519 and grass polygons','limits':'Public mapped park polygons and training vegetation-class support. No measured individual tree or exact grade, land surface is visual-only.'};(d/'geometry-1096-private.json').write_text(json.dumps(record,indent=2));(d/'report-1096-public.json').write_text(json.dumps({'mappedPolygons':len(rows),'mappedWoodPolygons':sum(r['type']=='wood' for r in rows),'sourceSupportedInferredCanopyCenters':len(trees),'trainingViews':len(V),'limits':record['limits'],'attribution':record['attribution']},indent=2));print(len(rows),len(trees),flush=True)
I=Image.new('RGB',(650,900),'#20374a');dr=ImageDraw.Draw(I);tx=lambda x,z:((x+65)*3+10,(z+600)*3+10)
for q in rows:dr.polygon([tx(*x) for x in q['xz']],fill={'park':'#8d9574','wood':'#365c3b','grass':'#6e9e5a'}[q['type']],outline='#ddd')
for t in trees:
 x,z=t['centerXZ'];u,v=tx(x,z);r=t['canopyRadiusM']*3;dr.ellipse((u-r,v-r,u+r,v+r),fill='#327b48',outline='#d2ff9b')
dr.text((10,10),'Mapped park / wood / grass; inferred source-supported crowns',fill='white');I.save(d/'map-proof-1096-public.png')

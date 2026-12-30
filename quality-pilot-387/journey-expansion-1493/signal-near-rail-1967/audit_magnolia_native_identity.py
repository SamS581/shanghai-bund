"""Read-only named mapped Magnolia native object identity, exact material and
source-path visibility; public footprint/architect height only reference.
No inferred scene mutation or rendering."""
import bpy,json,numpy as np,collections
from pathlib import Path
from mathutils import Vector
P=Path.cwd();s=bpy.context.scene;assert 'integrated-static-cache' in bpy.data.filepath;D=json.load((P/'magnolia-public-map-native-private.json').open());V=np.array(D['footprintNativeXY']);lo=V.min(0);hi=V.max(0);center=V[:-1].mean(0);C=json.load((P/'magnolia-train-cameras-private.json').open());B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
def vis(c,ok=True):
 ok=ok and not c.hide_render;r={o.name for o in c.objects if ok}
 for a in c.children:r.update(vis(a,ok))
 return r
names=vis(s.collection);dep=bpy.context.evaluated_depsgraph_get();objs=[]
for o in s.objects:
 if o.type!='MESH':continue
 bb=np.array([list(o.matrix_world@Vector(v))for v in o.bound_box]);a,b=bb.min(0),bb.max(0)
 if not any(k in o.name.lower() for k in ('442978949','magnolia','sinar mas')):
  if np.any(b[:2]<lo-8)or np.any(a[:2]>hi+8)or b[2]<80 or max(b[:2]-a[:2])>180:continue
 mats=[]
 for m in o.data.materials:
  if not m:continue
  nodes=[]
  if m.use_nodes:
   for n in m.node_tree.nodes:
    q=dict(name=n.name,type=n.type)
    if n.type=='TEX_IMAGE' and n.image:q.update(image=n.image.name,size=list(n.image.size),packed=bool(n.image.packed_file))
    nodes.append(q)
  mats.append(dict(name=m.name,nodes=nodes))
 objs.append(dict(name=o.name,visible=o.name in names and not o.hide_render,bounds=[a.tolist(),b.tolist()],vertices=len(o.data.vertices),polygons=len(o.data.polygons),materials=mats));print(o.name,len(o.data.vertices),np.round(a,1),np.round(b,1),[m['name']for m in mats],flush=True)
def first(O,d,dist=2500):
 O=Vector(O);d=Vector(d).normalized();remaining=dist
 for _ in range(40):
  hit,loc,n,ix,o,M=s.ray_cast(dep,O,d,distance=remaining)
  if not hit:return None
  if not o.hide_render and o.name in names:return dict(name=o.name,point=list(loc))
  delta=(loc-O).length+.03;O=loc+d*.03;remaining-=delta
  if remaining<=0:return None
 return None
rows=[]
for c in C[::2]:
 O=B@np.array(c['cameraLocalM']);records=[]
 for z in [80,120,160,200,240,280,315]:
  q=np.r_[center,z];h=first(O,q-O);records.append(dict(heightM=z,hit=h))
 rows.append(dict(row=c['row'],probes=records));print(c['row'],[(a['heightM'],a['hit']['name']if a['hit']else 'miss')for a in records],flush=True)
(P/'magnolia-native-identity-audit-private.json').write_text(json.dumps(dict(objects=objs,views=rows,limits='Native actual object bounds/material/first rendered-visible rays toward public mapped footprint center at fixed elevations; no guarantee source silhouette or accurate grade. No mutation/render.'),indent=2))

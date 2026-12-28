"""Audit current real scene components near a footprint before replacing any
generic mapped proxy. Read only; no modification of existing scene."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=json.load(open(R/'northern-skyline-twin-adjacent-textured-private.json'))+json.load(open(R/'northern-west-backdrop-textured-private.json'));out=[]
for d in Q:
 P=np.asarray(d['baseWithoutClosingVertex']);lo=P.min(0);hi=P.max(0);c=P.mean(0);objects=[]
 for o in bpy.context.scene.objects:
  if o.type!='MESH' or o.hide_render:continue
  bbox=np.array([tuple(o.matrix_world@__import__('mathutils').Vector(v))for v in o.bound_box]);a,b=bbox.min(0),bbox.max(0)
  if (b[:2]<lo-3).any() or (a[:2]>hi+3).any() or b[2]<5:continue
  if np.linalg.norm(np.ptp(bbox[:,:2],axis=0))<180:
   objects.append(dict(object=o.name,bounds=[a.tolist(),b.tolist()],faces=len(o.data.polygons),vertices=len(o.data.vertices)))
  elif 'proxy' in o.name.lower():
   m=o.data;V=np.asarray([tuple(o.matrix_world@v.co)for v in m.vertices]);par=np.arange(len(V))
   def root(x):
    while x!=par[x]:par[x]=par[par[x]];x=par[x]
    return x
   for f in m.polygons:
    ids=list(f.vertices);r=root(ids[0])
    for v in ids[1:]:par[root(v)]=r
   groups={}
   for f in m.polygons:groups.setdefault(int(root(f.vertices[0])),[]).append(f.index)
   for fs in groups.values():
    ids=sorted({v for f in fs for v in m.polygons[f].vertices});X=V[ids];a,b=X.min(0),X.max(0)
    if (b[:2]<lo-3).any() or (a[:2]>hi+3).any() or b[2]<5:continue
    objects.append(dict(object=o.name,componentFaceIndices=fs,componentVertexIndices=ids,bounds=[a.tolist(),b.tolist()],faces=len(fs),vertices=len(ids),centroidDistanceM=float(np.linalg.norm(X[:,:2].mean(0)-c))))
 out.append(dict(id=d['publicOSMWay'],objects=objects));print('candidate',d['publicOSMWay'],'overlapping components',[(o['object'],o['faces'],np.round(o['bounds'],1).tolist())for o in objects],flush=True)
(R/'recovered-twin-west-proxy-overlap-private.json').write_text(json.dumps(out,indent=2))


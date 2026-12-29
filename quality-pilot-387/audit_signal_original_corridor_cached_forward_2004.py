"""Diagnose actual forward training source-camera visible surfaces and canopy
occlusion versus inferred mapped geometry, without changing selected scene."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector,Matrix
root=Path.cwd()/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;c=s.camera
assert 'integrated-static-cache' in bpy.data.filepath
C={q['row']:q for q in json.load(open(R/'original-corridor-sixth-forward-train-cameras-private.json'))};B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
out=[]
dep=bpy.context.evaluated_depsgraph_get()
for i in [150,156,162]:
 q=C[i];assert q['part']=='train';M=np.asarray(q['cameraFrame']);orig=Vector(B@np.asarray(q['cameraLocalM']))
 for y in [160,220,280,340,400]:
  for x in [45,110,175,240,305,370,435,500]:
   direction=Vector(B@M.T@np.r_[(np.array([x,y])-q['principal'])/q['focalPx'],1.]);direction.normalize()
   hit,l,n,ix,o,m=s.ray_cast(dep,orig,direction,distance=3000)
   v=dict(row=i,xy=[x,y],hit=bool(hit))
   if hit:
    v.update(object=o.name,distanceM=(l-orig).length,world=list(l),faceIndex=ix)
   out.append(v)
# Identify inferred building proxy components responsible for the sampled geometry.
from collections import Counter
print('hits',Counter(q.get('object')for q in out),flush=True)
objs={q['object']for q in out if q.get('object') and any(v in q['object'].lower()for v in ('building','city','mapped','context','proxy','facade'))};meta=[]
for n in objs:
 o=bpy.data.objects[n];m=o.data;meta.append(dict(name=n,vertices=len(m.vertices)if o.type=='MESH'else 0,dimensions=list(o.dimensions),location=list(o.location)))
print('candidate objects',meta,flush=True)
(R/'original-corridor-sixth-forward-visible-audit-private.json').write_text(json.dumps(dict(rays=out,candidateObjects=meta),indent=2))

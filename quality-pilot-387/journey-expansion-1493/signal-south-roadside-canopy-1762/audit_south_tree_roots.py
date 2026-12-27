"""Read-only root and existing foliage clearance audit for two tentative source-aligned trunks."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
from collections import Counter
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-south-roadside-canopy-1762';roots={'B':[214.18,581.14],'A':[218.85,585.59]}
s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();report={}
for name,(x,z)in roots.items():
 rays=[]
 for dx,dz in [(0,0),(.3,0),(-.3,0),(0,.3),(0,-.3),(1.,0),(-1.,0)]:
  hit,p,normal,idx,ob,m=s.ray_cast(dg,Vector((x+dx,-z-dz,25)),Vector((0,0,-1)),distance=50)
  rays.append({'xz':[x+dx,z+dz],'object':ob.name if hit else None,'y':float(p.z)if hit else None})
 near=[]
 for ob in s.objects:
  if ob.type!='MESH' or ob.hide_render:continue
  C=np.array([tuple(ob.matrix_world@Vector(q))for q in ob.bound_box]);lo=C.min(0);hi=C.max(0)
  if hi[0]<x-4 or lo[0]>x+4 or hi[1]<-z-4 or lo[1]>-z+4 or hi[2]<.5:continue
  # Only near leaves or elevated local structure, not pavement.
  if len(ob.data.vertices)>1500000:continue
  V=np.array([tuple(ob.matrix_world@q.co)for q in ob.data.vertices]);q=np.linalg.norm(V[:,[0,1]]-[x,-z],axis=1)<4.;q &= (V[:,2]>.5)&(V[:,2]<13.)
  if q.any():near.append({'object':ob.name,'verticesWithin4m':int(q.sum()),'zRange':V[q,2].min().item() if q.any() else None})
 report[name]={'rootXZ':[x,z],'rays':rays,'nearElevatedGeometry':near}
(O/'south-root-audit-private.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

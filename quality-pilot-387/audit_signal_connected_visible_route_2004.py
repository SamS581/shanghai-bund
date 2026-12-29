"""Audit all actual render-visible walk surfaces, not just a single material
object, and compare the underlying local navigation floor. No scene changes."""
import bpy,numpy as np,json
from mathutils import Vector
from collections import Counter
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];P=C[:,[0,2,1]]*[1,-1,1]
scene=bpy.context.scene;scene.frame_set(85);bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();records=[];objects={}
for i in range(5,len(P)-3,6):
 center=P[i,:2];f=P[min(i+3,len(P)-1),:2]-P[max(i-3,0),:2];f=f/np.linalg.norm(f);u=np.array([-f[1],f[0]])
 grid=[];top=Counter();walk=Counter()
 for along in np.linspace(-7,7,15):
  for side in np.linspace(-4.5,4.5,11):
   xy=center+along*f+side*u;pos=Vector((xy[0],xy[1],P[i,2]+4));a=None;b=None
   for _ in range(40):
    hit,l,n,ix,o,m=scene.ray_cast(deps,pos,Vector((0,0,-1)),distance=18)
    if not hit:break
    if n.z>.55:
     name=o.name
     if a is None and not o.hide_render:
      p=o.data.polygons[ix] if o.type=='MESH' and ix<len(o.data.polygons) else None
      mat=o.data.materials[p.material_index].name if p is not None and len(o.data.materials)>p.material_index and o.data.materials[p.material_index] else None
      a=dict(name=name,z=float(l.z),material=mat);top[name]+=1
      if name not in objects:objects[name]=dict(hideRender=bool(o.hide_render),materials=[m.name for m in o.data.materials if m] if o.type=='MESH' else [],meshVertices=len(o.data.vertices) if o.type=='MESH' else None)
     if b is None and any(k in name.lower() for k in ('upper path','upper promenade','upper deck','promenade paving')):
      b=dict(name=name,z=float(l.z));walk[name]+=1
    if a is not None and b is not None:break
    pos=l+Vector((0,0,-.015))
   grid.append(dict(along=float(along),side=float(side),visible=a,nav=b))
 rec=dict(row=int(i),center=center.tolist(),forward=f.tolist(),side=u.tolist(),topCounts=dict(top.most_common()),navCounts=dict(walk.most_common()),grid=grid)
 records.append(rec);print('row',i,'top',top.most_common(5),'nav',walk.most_common(3),flush=True)
(R/'connected-visible-route-audit-private.json').write_text(json.dumps(dict(records=records,objects=objects,limits='Actual evaluated scene ray surfaces and render-hide status; not a surveyed route or proof of directly captured material.'),indent=2))

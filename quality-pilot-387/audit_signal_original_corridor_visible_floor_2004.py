"""Audit current rendered physical route against the original full 490 m
capture's exact pose datum. All pose positions are allowed for navigation
audit only; no holdout image or color is read."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
from collections import Counter
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';D=json.load(open(R/'original-corridor-pose-split-private.json'));P=np.array([q['cameraLocalM']for q in D['poses']])[:,[0,2,1]]*[1,-1,1]
scene=bpy.context.scene;scene.frame_set(85);bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();records=[]
for i in list(range(0,len(P),8))+([len(P)-1] if (len(P)-1)%8 else []):
 center=P[i,:2];f=P[min(i+3,len(P)-1),:2]-P[max(i-3,0),:2];f=f/np.linalg.norm(f);u=np.array([-f[1],f[0]])
 grid=[];top=Counter();walk=Counter()
 for along in (-3.,0.,3.):
  for side in (-7.5,-5.,-3.,-1.5,0.,1.5,3.,5.,7.5):
   xy=center+along*f+side*u;pos=Vector((xy[0],xy[1],P[i,2]+5));a=None;b=None
   for _ in range(40):
    hit,l,n,ix,o,m=scene.ray_cast(deps,pos,Vector((0,0,-1)),distance=18)
    if not hit:break
    if n.z>.55:
     name=o.name
     if a is None and not o.hide_render:
      p=o.data.polygons[ix] if o.type=='MESH' and ix<len(o.data.polygons) else None
      mat=o.data.materials[p.material_index].name if p is not None and len(o.data.materials)>p.material_index and o.data.materials[p.material_index] else None
      a=dict(name=name,z=float(l.z),material=mat);top[name]+=1
     if b is None and any(k in name.lower() for k in ('upper path','upper promenade','upper deck','promenade paving')):
      b=dict(name=name,z=float(l.z));walk[name]+=1
    if a is not None and b is not None:break
    pos=l+Vector((0,0,-.015))
   grid.append(dict(along=along,side=side,visible=a,nav=b))
 rec=dict(poseRow=int(i),center=center.tolist(),forward=f.tolist(),side=u.tolist(),topCounts=dict(top.most_common()),navCounts=dict(walk.most_common()),grid=grid)
 records.append(rec);print('row',i,'top',top.most_common(4),'nav',walk.most_common(2),flush=True)
(R/'original-corridor-physical-floor-audit-private.json').write_text(json.dumps(dict(records=records,limits='Actual rendered physical ray surface; no source holdout appearance used.'),indent=2))

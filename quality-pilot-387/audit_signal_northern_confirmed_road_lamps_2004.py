"""Read-only scene support and nearby existing lamp audit for manually
confirmed true streetlight heads from three training photographs."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';D=json.loads((R/'northern-dusk-lamp-tracks-private.json').read_text());s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();res=[]
for k in (11,28):
 x,y,z=D[k]['point'];target=Vector((x,-z,y));loc=target+Vector((0,0,.4));ground=None
 for _ in range(40):
  hit,l,n,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=25)
  if not hit:break
  if n.z>.65 and any(t in o.name.lower()for t in ('terrain','road','paving','ground','plaza','footway','walk','deck','land')):
   ground=(l,o.name);break
  loc=l+Vector((0,0,-.025))
 lights=[]
 for o in s.objects:
  if o.type!='LIGHT':continue
  p=o.matrix_world.translation;dist=(p-target).length
  if dist<18:lights.append({'name':o.name,'distanceM':float(dist),'type':o.data.type,'energy':float(o.data.energy),'color':list(o.data.color),'position':list(p)})
 meshes=[]
 for o in s.objects:
  if o.type!='MESH' or o.hide_render or not any(t in o.name.lower()for t in ('lamp','luminaire','lantern','streetlight','street light','road light','pole')):continue
  bb=np.array([list(o.matrix_world@Vector(v))for v in o.bound_box]);lo=bb.min(0);hi=bb.max(0);p=np.array(target);d=np.linalg.norm(np.maximum(np.maximum(lo-p,p-hi),0))
  if d<4:meshes.append({'object':o.name,'boundsDistanceM':float(d),'sizeM':list(hi-lo)})
 rec={'candidate':k,'head':list(target),'sourceMedianPixelError':D[k]['medianPixelError'],'actualGround':list(ground[0])if ground else None,'actualGroundObject':ground[1]if ground else None,'heightAbovePhysicalGroundM':float(target.z-ground[0].z)if ground else None,'nearbyExistingLights':sorted(lights,key=lambda x:x['distanceM'])[:10],'nearbyFixtureMeshes':sorted(meshes,key=lambda x:x['boundsDistanceM'])[:20]};res.append(rec)
 print(k,'groundHeight',rec['heightAbovePhysicalGroundM'],'nearest lights',[(x['name'],round(x['distanceM'],2))for x in rec['nearbyExistingLights'][:5]],'nearby meshes',[(x['object'],round(x['boundsDistanceM'],2))for x in rec['nearbyFixtureMeshes'][:8]],flush=True)
(R/'northern-confirmed-road-lamps-audit-private.json').write_text(json.dumps(res,indent=2))

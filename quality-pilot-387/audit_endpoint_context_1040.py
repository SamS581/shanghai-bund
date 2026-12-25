"""Actual scene endpoint terrain/fixture audit on mapped continuation.
Sample only visual-only outside walk envelope. No added inferred walkability."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'endpoint-map-1039';plan=json.load(open(d/'endpoint-map-1039-public.json'))
hook=bpy.app.driver_namespace['apply_selected_923'];hook('dusk');bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();s=bpy.context.scene
# Sparse downward probes identify actual surface or water, not assumed
# ground at every station. Avoid evaluating pedestrian/crowd identity.
rows=[]
for q in plan['visualOnlyStations'][::6]:
 z=q['stationM'];x=q['mappedPedestrianX'];w=q['mappedWaterEdgeX'];r={'direction':q['direction'],'stationM':z,'mappedPedestrianX':x,'mappedWaterEdgeX':w,'probes':[]}
 for label,xx in [('path',x),('railNearBank',w-1.8),('westStrip',x-6)]:
  ok,v,n,i,o,m=s.ray_cast(deps,Vector((xx,-z,15)),Vector((0,0,-1)),distance=40)
  r['probes'].append({'label':label,'worldXZ':[xx,z],'hit':bool(ok),'object':o.name if ok else None,'elevationM':float(v.z) if ok else None})
 rows.append(r)
fixtures=[]
for o in bpy.data.objects:
 if o.type not in ('MESH','CURVE','LIGHT') or o.hide_render or not any(k in o.name.lower() for k in ('lamp','rail','pier','hedge','tree','pavement','seawall','curb')):continue
 v=np.asarray([o.matrix_world@Vector(a) for a in o.bound_box]);lo=v.min(0);hi=v.max(0);minz=-hi[1];maxz=-lo[1]
 if maxz<-430 or minz>450 or (minz>=-201.24 and maxz<=294.01):continue
 if hi[0]<-100 or lo[0]>230:continue
 fixtures.append({'name':o.name,'boundsM':[[float(lo[0]),float(lo[2]),float(minz)],[float(hi[0]),float(hi[2]),float(maxz)]]})
rep={'sampledStations':len(rows),'probes':rows,'outsideEnvelopeFixtureCount':len(fixtures),'fixtures':fixtures,'limits':'Actual current Blender downward ray hits in visual-only mapped extension, approximate map/capture discrepancy. No new geometry or walkable ground assertion.'};(d/'actual-endpoint-audit-1040-private.json').write_text(json.dumps(rep,indent=2));print({'samples':len(rows),'fixtures':len(fixtures)})

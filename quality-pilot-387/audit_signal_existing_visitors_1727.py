"""Existing physical visitor mesh inventory and local density using geometry only.
No personal identities/source images; no scene changes."""
import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-local-visitor-audit-1727';O.mkdir(exist_ok=True);s=bpy.context.scene
def local(v):return [float(v[0]),float(v[2]),-float(v[1])]
rows=[]
for o in s.objects:
 if o.hide_render or o.type!='MESH' or not ('HSRD' in o.name or 'visitor' in o.name.lower()) or 'body' not in o.name.lower():continue
 V=np.array([local(o.matrix_world@Vector(q))for q in o.bound_box]);lo=V.min(0);hi=V.max(0);center=(lo+hi)/2
 if not (.8<hi[1]-lo[1]<2.5 and hi[0]-lo[0]<2.5 and hi[2]-lo[2]<2.5):continue
 rows.append({'object':o.name,'mesh':o.data.name,'originXYZ':local(o.location),'footXYZ':[float(center[0]),float(lo[1]),float(center[2])],'bboxMin':lo.tolist(),'bboxMax':hi.tolist(),'height':float(hi[1]-lo[1]),'verts':len(o.data.vertices),'triOrPoly':len(o.data.polygons),'materialNames':[x.name for x in o.data.materials if x]})
(O/'existing-visitor-inventory-private.json').write_text(json.dumps(rows,indent=2));rep={'visitorCount':len(rows),'uniqueMeshCount':len(set(x['mesh']for x in rows)),'boundsFootXZ':np.min([np.array(x['footXYZ'])[[0,2]]for x in rows],axis=0).tolist()if rows else [],'note':'Anonymous legacy HSRD figure mesh inventory; actual selected local density audit separate.'};(O/'existing-visitor-inventory-public.json').write_text(json.dumps(rep,indent=2));print(rep)

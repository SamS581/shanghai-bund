"""Current ring candidate geometric first-visible hit audit.
No deletions. Compare observed legacy overlap to measured IFC footprint
and only then evaluate scoped candidate clipping."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387'
src=(p/'render_ring_apple_mall_1577.py').read_text()
exec(compile(src.split("print('1562 towers")[0],'physical_ring_1577','exec'))
mode(True);mode1577(True)
C0=np.array([cx-30.,Y+1.65,cz-math.sqrt(R0*R0-30**2)])
fw=np.array([1063.,32.,93.])-C0;fw/=np.linalg.norm(fw)
v0=world(fw);r0=v0.cross(Vector((0,0,1)));r0.normalize();u0=r0.cross(v0)
W,H=18,12;f=W*18./36;dg=bpy.context.evaluated_depsgraph_get();rows=[]
for y in range(H):
 for x in range(W):
  D=v0+(x+.5-W/2)/f*r0+(H/2-y-.5)/f*u0;D.normalize();pos=world(C0)
  for _ in range(40):
   hit,pt,nn,idx,obj,_=s.ray_cast(dg,pos,D,distance=20000)
   if not hit:break
   if obj.hide_render:pos=pt+D*.04;continue
   break
  if hit:rows.append(dict(x=x,y=y,object=obj.name,face=idx,xyz=[pt.x,pt.z,-pt.y],distance=(pt-world(C0)).length))
 print('row',y,len(rows),flush=True)
from collections import Counter
count=Counter(r['object'] for r in rows)
out=p/'journey-expansion-1493'/'ring-legacy-clips-1589';out.mkdir(exist_ok=True)
(out/'hit-grid-private.json').write_text(json.dumps(rows,indent=2))
rep={'grid':[W,H],'cameraWorldM':C0.tolist(),'firstVisibleObjects':dict(count.most_common()),'limits':'Geometric first-hit audit in current candidate; transparency not taken into account. No accepted deletions.'}
(out/'audit-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)

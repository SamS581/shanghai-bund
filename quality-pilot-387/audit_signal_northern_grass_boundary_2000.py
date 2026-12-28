"""Audit actual border/rail objects near the observed lawn region. No changes."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';P=np.load(R/'northern-grass-accepted-dusk-private.npz')['points'];c=P.mean(0);world=Vector((c[0],-c[2],c[1]));rows=[]
for o in bpy.context.scene.objects:
 if o.type!='MESH' or o.hide_render:continue
 n=o.name.lower()
 if not any(k in n for k in ('rail','guard','bench','seat','grass','lawn','verge','planter','tree','crown','trunk','landscape','terrain','stairs','stair','screen','wall')):continue
 p=np.array([list(o.matrix_world@Vector(v))for v in o.bound_box]);lo=p.min(0);hi=p.max(0);w=np.array(world);d=float(np.linalg.norm(np.maximum(np.maximum(lo-w,w-hi),0)))
 if d>20:continue
 rows.append({'object':o.name,'boundsMin':lo.tolist(),'boundsMax':hi.tolist(),'distanceM':d,'vertices':len(o.data.vertices),'materials':[m.name if m else ''for m in o.data.materials]})
rows.sort(key=lambda x:x['distanceM']);(R/'northern-grass-boundary-objects-private.json').write_text(json.dumps(rows,indent=2));print([(r['object'],round(r['distanceM'],2),r['vertices'])for r in rows[:30]],flush=True)

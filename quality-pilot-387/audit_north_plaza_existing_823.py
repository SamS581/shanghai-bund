"""Inspect existing north-end mesh identity and overlap with source-based
terrace candidate. Distinguish mapped ground, hedge, and prior generic
plaza surfaces before changing geometry."""
import bpy,json,numpy as np
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-plaza-817';rows=[]
for o in bpy.data.objects:
 if o.type!='MESH' or o.hide_render:continue
 if not any(k in o.name.lower() for k in ['pav','hedge','leaf','bench','plaza','ground','terrace','road','wall','stair','plant','land','rail','tree']):continue
 V=np.array([o.matrix_world@Vector(q) for q in o.bound_box]);V=V[:,[0,2,1]];V[:,2]*=-1
 lo=V.min(0);hi=V.max(0)
 if lo[0]>6 or hi[0]<-31 or lo[2]>-190 or hi[2]<-225:continue
 rows.append({'name':o.name,'lo':lo.tolist(),'hi':hi.tolist(),'faces':len(o.data.polygons),'materials':[m.name for m in o.data.materials if m]})
(p/'existing-823-private.json').write_text(json.dumps(rows,indent=2));print('823',[(r['name'],r['faces'],[round(v,1) for v in r['lo']],[round(v,1) for v in r['hi']]) for r in rows],flush=True)

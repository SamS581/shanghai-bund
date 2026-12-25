"""Inspect lamp/physical light separation against geometry, no new observations."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387'
shades=[]
for o in bpy.data.objects:
 if o.type=='MESH' and o.name.startswith('luminous lamp shade'):
  pts=np.array([list(o.matrix_world@Vector(v)) for v in o.bound_box])
  lo=pts.min(0);hi=pts.max(0);shades.append((o.name,lo,hi,(lo+hi)/2))
lights=[o for o in bpy.data.objects if o.type=='LIGHT' and o.name.startswith('lamp light external')]
rows=[]
for o in lights:
 c=np.array(o.matrix_world.translation);name,lo,hi,center=min(shades,key=lambda q:np.linalg.norm(q[3]-c));d=c-center
 rows.append(dict(light=o.name,shade=name,lightPosition=c.tolist(),shadeCenter=center.tolist(),lightOffsetM=d.tolist(),insideBounds=bool(((c>=lo)&(c<=hi)).all()),shadeBounds=[lo.tolist(),hi.tolist()]))
r={'lightCount':len(lights),'shadeCount':len(shades),'insideShadeBounds':sum(x['insideBounds'] for x in rows),'medianOffsetM':np.median([x['lightOffsetM'] for x in rows],0).tolist(),'rows':rows}
(p/'lamp-emitter-audit-542-private.json').write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='rows'});print(rows[:3])

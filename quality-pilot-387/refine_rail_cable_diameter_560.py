"""Observed fine cable profile has more readable dark steel than prior
under-resolved 13mm vertical hexagon. Candidate diameter ~21mm, conservative
given native pixel width (not a measured engineering dimension)."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';rows=[]
for o in bpy.data.objects:
 if o.type!='MESH' or not o.name.startswith('steel tension wire'):continue
 v=np.array([list(o.matrix_world@q.co) for q in o.data.vertices]);a=v.reshape(-1,6,3);rng=np.ptp(a,axis=1);assert rng.max()<.08
 c=a.mean(1)[:,None,:];a=c+(a-c)*1.62
 inv=o.matrix_world.inverted()
 for i,q in enumerate(a.reshape(-1,3)):o.data.vertices[i].co=inv@Vector(q)
 o.data.update();rows.append({'name':o.name,'rings':len(a),'oldMedianVerticalDiameterM':float(np.median(rng[:,2])),'newMedianVerticalDiameterM':float(np.median(np.ptp(a,axis=1)[:,2]))})
(p/'rail-cable-560-report.json').write_text(json.dumps({'wires':rows,'limits':'Candidate 1.62x ring thickness; profile and cap centers unchanged. Needs actual close walking and independent photo comparisons.'},indent=2));bpy.context.scene.render.use_persistent_data=False;bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-560-rail-profile-candidate.blend'))

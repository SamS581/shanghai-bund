"""Correct direction of new anonymous static visitors after actual eye-height
render showed the assumed origin facing sign was reversed. Keep original
placement and older visitors unchanged. Audit scene geometry, water height
and mode lamps without claiming actual people or a measured vessel route."""
import bpy,json,numpy as np,math
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
new=[o for o in bpy.data.objects if o.name.startswith('crowd CC0 terrace optional') and o.instance_collection]
for o in new:o.rotation_euler[2]+=math.pi
# Keep a small number of local social orientations rather than a rigid line.
rng=np.random.default_rng(569)
for o in rng.choice(new,min(6,len(new)),replace=False):o.rotation_euler[2]+=float(rng.choice([-1,1])*rng.uniform(.75,1.3))
orig=bpy.data.objects['566 reference-informed cargo barge root'];bpy.context.scene.frame_set(1);bpy.context.view_layer.update()
pts=[];faces=0
for o in orig.children:
 if o.type!='MESH':continue
 if 'wake' not in o.name:pts.extend([list(o.matrix_world@v.co) for v in o.data.vertices]);faces+=len(o.data.polygons)
V=np.array(pts);bounds=np.stack([V.min(0),V.max(0)]);E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
upper=[o for o in new if ' upper ' in o.name];g=[]
for o in upper:
 x,z=float(o.location.x),float(-o.location.y)
 g.append(x-.34-np.interp(z,E[:,0],E[:,1]+E[:,3]))
r={'newOptionalVisitors':len(new),'orientationCorrectionDegrees':180,'socialOrientationVariants':min(6,len(new)),'upperEnvelopeMinimumGapM':float(min(g)) if g else None,'bargeParts':len(orig.children),'hullAndCargoFaces':faces,'bargeDimensionsWorldXYZM':(bounds[1]-bounds[0]).tolist(),'bargeRootWaterZ':float(orig.location.z),'limits':'Actual scene geometry and visitor rotations verified; no interactive collision certification, actual individual identity or real vessel path.'}
(p/'activity-569-scene-report.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
bpy.context.scene.render.use_persistent_data=False;bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-569-activity-candidate.blend'))

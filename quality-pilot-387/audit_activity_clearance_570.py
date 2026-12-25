"""Conservative actual collection-instance bounding boxes, not guessed person
radii. Check optional upper visitor envelope and wall clearance, and lower
floor contact. Hide only those optional instances that cannot fit."""
import bpy,json,numpy as np,math
from mathutils import Vector,Matrix
from mathutils.bvhtree import BVHTree
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);m=json.load(open(p/'terrace-565-measurements-private.json'));n=m['profiles'][0];zN=(-.84-n['yIntercept'])/n['ySlope']
def inner(z):return 6.55+.36*np.clip((z+58.6)/(zN+58.6),0,1)
new=[o for o in bpy.data.objects if o.name.startswith('crowd CC0 terrace optional') and o.instance_collection]
def pts(o):
 c=o.instance_collection;M=o.matrix_world@Matrix.Translation(-Vector(c.instance_offset));V=[]
 for q in c.all_objects:
  if q.type=='MESH':
   T=M@q.matrix_world;V.extend([list(T@Vector(b)) for b in q.bound_box])
 return np.array(V)
floor=bpy.data.objects['565 physical recessed terrace steps and inferred lower landing'];deps=bpy.context.evaluated_depsgraph_get();B=BVHTree.FromObject(floor,deps);fix=0;hide=0;low=[]
bpy.context.view_layer.update()
for o in new:
 V=pts(o)
 if not len(V):continue
 if ' upper ' in o.name:
  zz=-V[:,1];gap=float(np.min(V[:,0]-np.interp(zz,E[:,0],E[:,1]+E[:,3])));wall=float(np.min(inner(zz)-V[:,0]))
  shift=max(0.,.045-gap)
  if wall-shift<.035:
   o.hide_render=True;o.hide_viewport=True;hide+=1
  elif shift>0:
   o.location.x+=shift;fix+=1
 else:
  x,y=o.location.x,o.location.y;P,_,_,_=B.ray_cast(Vector((x,y,2)),Vector((0,0,-1)),10)
  if P is None:o.hide_render=True;o.hide_viewport=True;hide+=1;continue
  delta=float(P.z-V[:,2].min())
  if abs(delta)>.035:o.location.z+=delta;fix+=1
  low.append(delta)
bpy.context.view_layer.update();gs=[];ws=[]
for o in new:
 if o.hide_render or ' upper ' not in o.name:continue
 V=pts(o);zz=-V[:,1];gs.append(float(np.min(V[:,0]-np.interp(zz,E[:,0],E[:,1]+E[:,3]))));ws.append(float(np.min(inner(zz)-V[:,0])))
r={'optionalVisitorsAdded':len(new),'hiddenForPhysicalFit':hide,'adjusted':fix,'visibleUpper':len(gs),'visibleLower':sum(' lower ' in o.name and not o.hide_render for o in new),'minimumUpperBoundsGapM':float(min(gs)) if gs else None,'minimumWallGapM':float(min(ws)) if ws else None,'maxLowerOriginalFootGapM':float(max(map(abs,low))) if low else None,'limits':'Conservative actual transformed collection-instance bounding boxes and vertical floor probes. Optional entourage remains simulated, no interactive path certification.'}
(p/'activity-570-clearance-report.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
bpy.context.scene.render.use_persistent_data=False;bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-570-activity-candidate.blend'))

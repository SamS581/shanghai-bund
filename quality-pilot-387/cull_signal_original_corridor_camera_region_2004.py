"""Conservative temporary camera-region render culling to bound CPU memory.
Only mesh/instance objects entirely outside an expanded view and beyond a
near-context distance are hidden; camera, environment, lights retained.
No deletion, no saved scene mutation, no claimed exact lighting equivalence."""
import bpy,numpy as np
from mathutils import Vector
def cull(camera,margin=1.55,near=24.):
 s=bpy.context.scene;bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();inv=camera.matrix_world.inverted();origin=camera.matrix_world.translation;tx=np.tan(camera.data.angle_x/2)*margin;ty=np.tan(camera.data.angle_y/2)*margin;hidden=[];restore=[];cache={}
 def bounds(o):
  if o.type=='MESH':
   e=o.evaluated_get(dep);return [o.matrix_world@Vector(v) for v in e.bound_box]
  if o.instance_type=='COLLECTION' and o.instance_collection:
   col=o.instance_collection
   if col.name not in cache:
    vv=[]
    for m in col.all_objects:
     if m.type!='MESH':continue
     vv += [m.matrix_world@Vector(v)-col.instance_offset for v in m.bound_box]
    if not vv:return []
    a=np.asarray(vv);lo=a.min(0);hi=a.max(0);cache[col.name]=[Vector((x,y,z))for x in (lo[0],hi[0])for y in (lo[1],hi[1])for z in (lo[2],hi[2])]
   return [o.matrix_world@v for v in cache[col.name]]
  return []
 for o in s.objects:
  if o.hide_render or not (o.type=='MESH' or o.instance_type=='COLLECTION'):continue
  vv=bounds(o)
  if not vv:continue
  a=np.asarray(vv);lo=a.min(0);hi=a.max(0);center=Vector((lo+hi)*.5);r=float(np.linalg.norm(hi-lo)*.5);dist=(center-origin).length
  if dist-r<near or r>1500:continue
  q=inv@center;z=-q.z
  # Sphere/frustum half-space tests with large safety margin. We only
  # cull objects proven outside the broad render region, not all unseen faces.
  outside=z+r < -near or abs(q.x)-z*tx > r*np.sqrt(1+tx*tx) or abs(q.y)-z*ty > r*np.sqrt(1+ty*ty)
  if not outside:continue
  restore.append(o);o.hide_render=True;hidden.append(o.name)
 bpy.context.view_layer.update()
 return restore,dict(hiddenMeshOrInstances=len(hidden),margin=margin,minimumNearContextM=near,limits='Temporary render scope; offscreen far geometry hidden conservatively. Entire mesh/instance sphere outside expanded view, no actual scene deletion. Lighting equivalence requires comparison.')
def restore(objects):
 for o in objects:o.hide_render=False
 bpy.context.view_layer.update()

"""Identify actual existing canopy/leaf objects near the measured local cell,
with geometry bounds, material names and instancing counts. No source pixels."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';c=np.load(O/'stairwell-local-platform-private.npz')['origin'];rows=[]
for ob in bpy.context.scene.objects:
 if ob.hide_render or ob.type!='MESH':continue
 name=ob.name.lower()
 if not any(k in name for k in ('tree','canopy','leaf','foliage','trunk','branch','hedge','shrub')):continue
 P=np.array([ob.matrix_world@Vector(v)for v in ob.bound_box]);lo=P.min(0);hi=P.max(0);closest=np.maximum(lo[:2]-[c[0],-c[2]],0)+np.minimum(hi[:2]-[c[0],-c[2]],0)
 if np.linalg.norm(closest)>70:continue
 rec={'name':ob.name,'worldBoundsBlender':[lo.tolist(),hi.tolist()],'vertices':len(ob.data.vertices),'polygons':len(ob.data.polygons),'materials':[], 'modifiers':[m.type for m in ob.modifiers]}
 for sl in ob.material_slots:
  m=sl.material
  if not m:continue
  v={'name':m.name}
  if m.use_nodes:
   v['nodes']=[]
   for n in m.node_tree.nodes:
    if n.type=='BSDF_PRINCIPLED':v['nodes'].append({'type':n.type,'baseColor':list(n.inputs['Base Color'].default_value),'baseColorLinked':n.inputs['Base Color'].is_linked,'roughness':n.inputs['Roughness'].default_value,'metallic':n.inputs['Metallic'].default_value,'subsurfaceWeight':n.inputs['Subsurface Weight'].default_value,'emissionStrength':n.inputs['Emission Strength'].default_value})
    if n.type=='TEX_IMAGE'and n.image:v['nodes'].append({'type':'TEX_IMAGE','name':n.image.name,'size':list(n.image.size)})
    if n.type=='BSDF_TRANSLUCENT':v['nodes'].append({'type':n.type})
  rec['materials'].append(v)
 rows.append(rec)
(O/'local-canopy-object-audit-public.json').write_text(json.dumps({'limits':'Selected dusk CP963 physical object bounds and material metadata near local geometry. Native actual camera source comparison separate.','objects':rows},indent=2));print('NEAR CANOPY OBJECTS',len(rows),[(a['name'],a['vertices'])for a in rows],flush=True)

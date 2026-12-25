"""Create alternate CC0 botanical collections with intact bark/foliage
textures, using source-relative autumn color as a modest material variant.
An analogue of actual measured canopy envelopes, not a species survey or
reconstruction of individual leaves.
"""
import bpy,json,hashlib
from mathutils import Vector
from pathlib import Path
root=Path.cwd()/'quality-pilot-387/street-trees-735';bpy.ops.wm.read_factory_settings(use_empty=True)
spec={'plane-tree':'c32b9fe0ec875a7adaca31fb5e0b5a7a7afb042d5518515c6de5813c7459f2cc','european-beech':'f0dc876f2eaebc9ee71777e3f459f9e0d4e5b70996e402db4b435d99d09fc526'}
rep={}
for key,sha in spec.items():
 f=root/(key+'.glb');assert hashlib.sha256(f.read_bytes()).hexdigest()==sha
 old=set(bpy.data.objects);bpy.ops.import_scene.gltf(filepath=str(Path('/tmp/bund-decompressed')/f.name));objs=list(set(bpy.data.objects)-old);bpy.context.view_layer.update()
 P=[o.matrix_world@Vector(v) for o in objs if o.type=='MESH' for v in o.bound_box];mn=[min(v[i] for v in P) for i in range(3)];mx=[max(v[i] for v in P) for i in range(3)];bnd=[mx[i]-mn[i] for i in range(3)];src=bpy.data.collections.new('735 source tree '+key)
 for o in objs:
  for c in list(o.users_collection):c.objects.unlink(o)
  src.objects.link(o)
 src.instance_offset=((mn[0]+mx[0])/2,(mn[1]+mx[1])/2,mn[2]);src.use_fake_user=True
 mats={m for o in objs if o.type=='MESH' for m in o.data.materials if m}
 for m in mats:m.name='735 '+key+' '+m.name
 print(key,'dimensions',bnd,'materials',[m.name for m in mats],flush=True)
 for i,tint in enumerate([(.81,.67,.48),(.91,.84,.65),(.68,.53,.38)]):
  col=bpy.data.collections.new(f'735 tree {key} {i}');col.instance_offset=src.instance_offset;col.use_fake_user=True;mapping={};mmap={}
  for o in objs:
   q=o.copy();q.name=col.name+' '+o.name;col.objects.link(q);mapping[o]=q
  for o,q in mapping.items():
   if o.parent in mapping:q.parent=mapping[o.parent]
   if q.type!='MESH':continue
   for j,m in enumerate(q.data.materials):
    if not m or not any(k in m.name.lower() for k in ['leaf','leaves','foliage']):continue
    if m not in mmap:
     z=m.copy();z.name=col.name+' autumn '+m.name;n=z.node_tree.nodes;l=z.node_tree.links
     bs=next((v for v in n if v.type=='BSDF_PRINCIPLED'),None)
     if bs:
      s=bs.inputs['Base Color']
      if s.is_linked:
       old=s.links[0].from_socket;q0=n.new('ShaderNodeMixRGB');q0.blend_type='MULTIPLY';q0.inputs[0].default_value=1.;q0.inputs[2].default_value=(*tint,1);l.new(old,q0.inputs[1]);l.new(q0.outputs[0],s)
      else:s.default_value=tuple(float(s.default_value[k])*tint[k] for k in range(3))+(1.,)
     mmap[m]=z
    q.material_slots[j].link='OBJECT';q.material_slots[j].material=mmap[m]
 rep[key]={'license':'CC0-1.0','page':'https://tevy.dev/models/'+key,'download':'https://tevy.dev/models/'+key+'/v1/lod0.glb','sha256':sha,'worldBoundsM':bnd,'triangles':sum(sum(len(f.vertices)-2 for f in o.data.polygons) for o in objs if o.type=='MESH'),'foliageMaterials':[m.name for m in mats if any(k in m.name.lower() for k in ['leaf','leaves','foliage'])]}
(root/'tree-templates-735-public.json').write_text(json.dumps(rep,indent=2));bpy.ops.wm.save_as_mainfile(filepath=str(root/'tree-templates-735.blend'))

"""Prepare reusable CC0 detailed vehicle geometry for simulated street traffic.
Three independently licensed tevy GLBs; no exact vehicle appearance or identity
is reconstructed from traffic photographs. Creates collection instances rather
than duplicating high-poly meshes per object. Original double-deck extension
uses CC0 bus lower deck and new generic modeled glazing/body geometry.
"""
import bpy,json,math,hashlib
from pathlib import Path
from mathutils import Vector
root=Path.cwd()/'quality-pilot-387/street-vehicles-726'
bpy.ops.wm.read_factory_settings(use_empty=True)
spec={
 'city-bus':('https://tevy.dev/models/city-bus','https://tevy.dev/models/city-bus/v1/lod0.glb','179db489f1b35c6413f08a676385f86d37478ae4089f204ece1c3fbfd009841c'),
 'family-sedan':('https://tevy.dev/models/family-sedan','https://tevy.dev/models/family-sedan/v1/lod1.glb','888340c9d14c2076639f40a339c4fe10913bd6afa5897538cdb6f6d58c314681'),
 'suv':('https://tevy.dev/models/suv','https://tevy.dev/models/suv/v1/lod0.glb',None)}
source_report={};templates={}
def bounds(objects):
 bpy.context.view_layer.update();pts=[o.matrix_world@Vector(v) for o in objects if o.type=='MESH' for v in o.bound_box]
 return [min(v[i] for v in pts) for i in range(3)],[max(v[i] for v in pts) for i in range(3)]
def color_map(m,col):
 if m is None or not m.use_nodes:return m
 bs=m.node_tree.nodes.get('Principled BSDF')
 if bs is None:bs=next((x for x in m.node_tree.nodes if x.type=='BSDF_PRINCIPLED'),None)
 if bs:
  for l in list(bs.inputs['Base Color'].links):m.node_tree.links.remove(l)
  bs.inputs['Base Color'].default_value=(*col,1.)
 m.diffuse_color=(*col,1.);return m
def lamp_marker(m):
 if not m.use_nodes:return
 s=m.name.lower();bs=next((x for x in m.node_tree.nodes if x.type=='BSDF_PRINCIPLED'),None)
 if not bs:return
 # Reflector and lamp glass are physical meshes. Add modest emission only to
 # actual source lamp materials, driven by the scene mode later.
 if any(a in s for a in ('light_front','light_rear','lamp_red','lamp_amber','headlight','headlamp','tail_light','taillight')):
  if 'housing' in s:return
  col=(1.,.75,.48,1.) if ('front' in s or 'head' in s) else (.8,.012,.008,1.) if ('rear' in s or 'red' in s or 'tail' in s) else (1.,.32,.02,1.)
  bs.inputs['Emission Color'].default_value=col;node=m.node_tree.nodes.new('ShaderNodeValue');node.name='730 traffic lamp strength';node['dusk']=1.6 if col[0]==1 else .7;node['night']=3.0 if col[0]==1 else 1.4;node.outputs[0].default_value=0.;m.node_tree.links.new(node.outputs[0],bs.inputs['Emission Strength'])
def import_asset(key):
 page,url,expected=spec[key];f=root/(key+'.glb');sha=hashlib.sha256(f.read_bytes()).hexdigest()
 if expected:assert sha==expected,key
 old=set(bpy.data.objects);bpy.ops.import_scene.gltf(filepath=str(Path('/tmp/bund-decompressed')/f.name));objs=list(set(bpy.data.objects)-old);assert objs
 mn,mx=bounds(objs);col=bpy.data.collections.new('730 template original '+key)
 for o in objs:
  for c in list(o.users_collection):c.objects.unlink(o)
  col.objects.link(o)
 col.instance_offset=((mn[0]+mx[0])/2,(mn[1]+mx[1])/2,mn[2])
 meshes=[o for o in objs if o.type=='MESH'];mats={m for o in meshes for m in o.data.materials if m}
 for m in mats:
  m.name='730 '+key+' '+m.name
  lamp_marker(m)
 source_report[key]={'page':page,'download':url,'license':'CC0-1.0','sha256':sha,'bytes':f.stat().st_size,'actualBlenderBoundsM':[mx[i]-mn[i] for i in range(3)],'triangles':sum(sum(len(f.vertices)-2 for f in o.data.polygons) for o in meshes),'meshObjects':len(meshes),'materials':sorted(m.name for m in mats)}
 print('source',key,source_report[key],flush=True);return col
def clone(col,name,paint):
 c=bpy.data.collections.new(name);c.instance_offset=col.instance_offset;mapping={};mcopy={}
 for o in col.objects:
  q=o.copy();q.name=name+' '+o.name;q.data=o.data;mapping[o]=q;c.objects.link(q)
 for o,q in mapping.items():
  if o.parent in mapping:q.parent=mapping[o.parent]
  if q.type=='MESH':
   for j,m in enumerate(q.data.materials):
    if m and ('paint_body' in m.name or m.name.endswith(' paint') or 'paint_body.' in m.name):
     if m not in mcopy:mcopy[m]=color_map(m.copy(),paint);mcopy[m].name=name+' body paint'
     q.material_slots[j].link='OBJECT';q.material_slots[j].material=mcopy[m]
 return c
for key in spec:
 c=import_asset(key);templates[key]=c
palette={'family-sedan':[(.65,.65,.66),(.027,.035,.045),(.23,.025,.024),(.055,.16,.19)],'suv':[(.52,.55,.58),(.055,.055,.045),(.24,.035,.026)],'city-bus':[(.038,.27,.21),(.7,.73,.72)]}
for key,colors in palette.items():
 for i,col in enumerate(colors):clone(templates[key],f'730 simulated {key} {i}',col)
# New generic double-deck derivative. Lower original body contains doors,
# detailed windows, wheels and interior. Remove only rooftop equipment and
# construct an upper body with window wall, posts, front/rear glazing,
# separate painted band and rounded new roof. Generic red/cream livery,
# not the identity/advertising of any specific photographed bus.
base=clone(templates['city-bus'],'730 simulated double-deck 0',(.38,.022,.026))
for o in list(base.objects):
 if 'roof_equipment' in o.name:bpy.data.objects.remove(o,do_unlink=True)
def mat(name,col,rough=.4,metal=0.):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*col,1.);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;return m
red=mat('730 double-deck red body',(.40,.022,.028),.32,.15);cream=mat('730 double-deck cream panel',(.69,.65,.52),.36,.05);dark=mat('730 upper tinted glass',(.055,.077,.085),.12,.12);trim=mat('730 black glass framing',(.018,.018,.016),.43);roofmat=mat('730 upper roof cream',(.65,.66,.61),.4)
def box(name,location,dims,mat,bev=0):
 bpy.ops.mesh.primitive_cube_add(size=1,location=location);o=bpy.context.object;o.name=name;o.dimensions=dims;bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
 if bev:
  b=o.modifiers.new('rounded edges','BEVEL');b.width=bev;b.segments=3;o.modifiers.new('weighted normals','WEIGHTED_NORMAL')
 o.data.materials.append(mat)
 for c in list(o.users_collection):c.objects.unlink(o)
 base.objects.link(o);return o
# Existing Blender imported bus runs length Y, up Z. Ground min near zero.
box('730 upper bus floor',(0,0,3.03),(2.52,11.92,.20),cream,.07)
box('730 upper bus roof',(0,0,4.29),(2.52,11.92,.25),roofmat,.12)
for sign in [-1,1]:
 box('730 upper painted side band',(sign*1.266,0,3.20),(.06,11.75,.27),red,.025)
 box('730 upper top side frame',(sign*1.266,0,4.13),(.06,11.75,.15),trim,.02)
 for j in range(8):
  yy=-5.16+j*1.46
  box('730 upper panorama glass',(sign*1.265,yy,3.69),(.045,1.34,.83),dark,.035)
  box('730 narrow window post',(sign*1.273,yy+.71,3.70),(.055,.09,.92),trim,.01)
 for end in [-1,1]:
  box('730 upper corner vertical',(sign*1.19,end*5.86,3.68),(.20,.20,1.09),red,.06)
for end in [-1,1]:
 box('730 upper end glass',(0,end*5.91,3.69),(2.21,.07,.83),dark,.05)
 box('730 upper end painted band',(0,end*5.91,3.20),(2.42,.09,.26),cream,.04)
 box('730 upper end frame',(0,end*5.95,4.13),(2.42,.09,.14),trim,.02)
 # central upper windscreen divider (thin molded trim)
 box('730 upper end glass mullion',(0,end*5.956,3.70),(.065,.055,.87),trim,.012)
# Keep source collections in asset library without scene instances. Mark
# fake users so unlinked assets survive save.
for c in bpy.data.collections:
 if c.name.startswith('730 '):c.use_fake_user=True
rep={'sources':source_report,'simulatedPaintVariants':{k:len(v) for k,v in palette.items()},'doubleDeck':'Original generic modeled upper deck added to CC0 city bus lower deck; no real brand/livery copied.','limits':'Generic traffic representation, not reconstruction of particular dynamic vehicles. Source GLB licenses recorded. Two alternative provider API responses were notice placeholders and excluded.'}
(root/'vehicle-template-730-public.json').write_text(json.dumps(rep,indent=2));print('vehicle collections',len([c for c in bpy.data.collections if c.name.startswith('730 simulated')]),flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(root/'vehicle-templates-730.blend'))

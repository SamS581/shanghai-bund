"""Generate original anonymous clothed visitor prototypes in isolated Blender.
MPFB core anatomy and selected system clothing/skin/hair are CC0. Use no
source-person images or identities. Fixed pose prototypes, not motion capture."""
import bpy,sys,os,json,math,numpy as np
from pathlib import Path
from mathutils import Quaternion,Vector
base=Path.cwd()/'restore/human-assets';sys.path.insert(0,str(base))
# Enable only this verified locally extracted extension in a factory-startup
# temporary Blender process. No global user preferences are saved.
import addon_utils
module='bl_ext.user_default.mpfb'
mod=addon_utils.enable(module,default_set=True,persistent=False) if module not in bpy.context.preferences.addons else __import__(module,fromlist=['register'])
assert mod is not None
from bl_ext.user_default.mpfb.services.humanservice import HumanService
from bl_ext.user_default.mpfb.services.targetservice import TargetService
from bl_ext.user_default.mpfb.services.objectservice import ObjectService
from bl_ext.user_default.mpfb.services.locationservice import LocationService
A=base/'system-selected'
def ap(sub,name,extension):return str(A/sub/name/(name+extension))
def attachment(body,sub,name,asset_type):
 p=Path(ap(sub,name,'.mhclo'));assert p.exists(),p
 return HumanService.add_mhclo_asset(str(p),body,asset_type=asset_type,subdiv_levels=0,material_type='GAMEENGINE',set_up_rigging=True,interpolate_weights=True)
def move_bone(rig,name,axis,angle):
 b=rig.pose.bones.get(name)
 if not b:return
 b.rotation_mode='QUATERNION'
 q=b.bone.matrix_local.to_quaternion();b.rotation_quaternion=q.inverted()@Quaternion(Vector(axis),math.radians(angle))@q
def create(i,female,skin,clothes,shoe,hair,pose,height,weight,tint):
 before=set(bpy.data.objects);macro=TargetService.get_default_macro_info_dict();macro.update(gender=.05 if female else .95,age=.49 if i%2 else .36,muscle=.43,weight=weight,height=height);macro['race']={'asian':.90,'caucasian':.06,'african':.04}
 body=HumanService.create_human(macro_detail_dict=macro);body.name=f'Original visitor {i} body'
 rig=HumanService.add_builtin_rig(body,'default')
 HumanService.set_character_skin(ap('skins',skin,'.mhmat'),body,skin_type='GAMEENGINE',material_instances=False)
 garment=attachment(body,'clothes',clothes,'Clothes');attachment(body,'clothes',shoe,'Clothes');attachment(body,'hair',hair,'Hair')
 # Subtle wardrobe color variation using source CC0 cloth texture as basis.
 for mat in garment.data.materials:
  if not mat or not mat.use_nodes:continue
  N,L=mat.node_tree.nodes,mat.node_tree.links
  for n in list(N):
   if n.type!='BSDF_PRINCIPLED':continue
   sock=n.inputs['Base Color'];
   if not sock.is_linked:continue
   src=sock.links[0].from_socket;mix=N.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';mix.inputs[0].default_value=1.;mix.inputs[2].default_value=(*tint,1.);L.new(src,mix.inputs[1]);L.new(mix.outputs[0],sock)
 # Eyes are included through a source audited low-res system eye mesh.
 eyes=attachment(body,'eyes','low-poly','Eyes')
 for name in ('upperarm01.L','upperarm01.R','upperleg01.L','upperleg01.R'):
  side=1 if name.endswith('.L') else -1
  move_bone(rig,name,(0,1,0),side*(31 if 'arm' in name else 7))
 # Arm swing / slight neck turn, modest asymmetry without extreme deformation.
 for side,sgn in [('L',1),('R',-1)]:
  move_bone(rig,'upperarm02.'+side,(1,0,0),sgn*pose*3.5)
  move_bone(rig,'upperleg02.'+side,(1,0,0),sgn*pose*3)
  move_bone(rig,'lowerarm01.'+side,(1,0,0),sgn*pose*2.5)
 if i%3==1:
  move_bone(rig,'upperarm02.L',(1,0,0),-20);move_bone(rig,'lowerarm01.L',(1,0,0),-35)
 elif i%3==2:
  move_bone(rig,'upperarm02.R',(1,0,0),-12);move_bone(rig,'lowerarm01.R',(1,0,0),-23)
 move_bone(rig,'head',(0,0,1),pose*12)
 bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();raw=[]
 for o in list(set(bpy.data.objects)-before):
  if o.type!='MESH':continue
  ev=o.evaluated_get(dep);mesh=bpy.data.meshes.new_from_object(ev,preserve_all_data_layers=True,depsgraph=dep);mesh.transform(o.matrix_world);ob=bpy.data.objects.new(f'Visitor {i} posed {o.name}',mesh);bpy.context.collection.objects.link(ob);raw.append(ob)
 assert raw
 for o in list(set(bpy.data.objects)-before-set(raw)):bpy.data.objects.remove(o,do_unlink=True)
 bpy.ops.object.select_all(action='DESELECT')
 for o in raw:o.select_set(True)
 bpy.context.view_layer.objects.active=raw[0];bpy.ops.object.join();o=bpy.context.object;o.name=f'2004 CC0 original anonymous visitor {i:02d}';v=np.array([v.co[:] for v in o.data.vertices]);low=v.min(0);high=v.max(0);assert 1.2<high[2]-low[2]<2.2,(low.tolist(),high.tolist())
 for p in o.data.vertices:p.co-=Vector((float((low[0]+high[0])/2),float((low[1]+high[1])/2),float(low[2])))
 # Keep all textures but bound dimensions for this CPU-oriented pilot.
 for mat in o.data.materials:
  if not mat or not mat.use_nodes:continue
  for n in mat.node_tree.nodes:
   if n.type=='TEX_IMAGE' and n.image:
    im=n.image;w,h=im.size
    if max(w,h)>1024:
     factor=1024/max(w,h);im.scale(max(1,round(w*factor)),max(1,round(h*factor)))
    if not im.packed_file:im.pack()
 o.location=(0,0,0);print('anonymous posed prototype',i,len(o.data.vertices),len(o.data.polygons),float(high[2]-low[2]),flush=True)
 return o
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
spec=[
(False,'young_asian_male','male_casualsuit03','shoes03','short01',-.7,.53,.45,(.72,.72,.72)),
(True,'young_asian_female','male_casualsuit05','shoes02','bob02',.8,.47,.45,(.85,.78,.70)),
(False,'middleage_asian_male','male_casualsuit01','shoes04','short02',1.0,.48,.60,(.72,.74,.78)),
(True,'middleage_asian_female','male_casualsuit05','shoes01','ponytail01',-.7,.44,.53,(.70,.69,.66)),
(False,'young_asian_male','male_casualsuit05','shoes02','short04',1.3,.57,.53,(.64,.69,.74)),
(True,'young_asian_female','male_casualsuit01','shoes03','long01',-.9,.53,.49,(.85,.80,.76)),
]
limit=int(os.environ.get('BUND_HUMAN_COUNT','4'));out=[]
for i,args in enumerate(spec[:limit]):out.append(create(i,*args))
bpy.ops.wm.save_as_mainfile(filepath=str(base/'anonymous_cc0_visitor_prototypes.blend'));print('saved',len(out),'independent anonymous prototypes',flush=True)

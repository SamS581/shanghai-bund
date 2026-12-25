"""Create textured, physically seated mid-distance avatars from official
MIT Microsoft Rocketbox characters and seated motion data. Animation
FBX bind pose differs from avatar T-pose; retarget absolute bone rotations
through target hierarchy, preserving its original limb lengths. Bake two
actual seated postures per character for offline preview; source rigs and
motion clips retained for future animation."""
import bpy,json,numpy as np,math
from pathlib import Path
from mathutils import Vector,Quaternion
P=Path.cwd()/'quality-pilot-387/assets/rocketbox-769';p=P/'Assets';D=json.load(open(P/'acquisition-770-public.json'));bpy.ops.wm.read_factory_settings(use_empty=True);scene=bpy.context.scene
# Capture absolute armature-local source rotations at separated frames.
motions={}
for sex in ['f','m']:
 for pose,frame in [('neutral_01',150),('relaxed_01',300)]:
  old=set(bpy.data.objects);f=p/'Animations/all_animations_max_motextr_static'/f'{sex}_sit_chair_idle_{pose}.max.fbx';bpy.ops.import_scene.fbx(filepath=str(f),use_image_search=False);objs=set(bpy.data.objects)-old;a=next(o for o in objs if o.type=='ARMATURE');scene.frame_set(frame);bpy.context.view_layer.update()
  motions[sex,pose]={'bones':{b.name:b.matrix.to_quaternion().copy() for b in a.pose.bones},'loc':a.matrix_world.translation.copy(),'rot':a.matrix_world.to_quaternion().copy(),'frame':frame,'source':str(f.relative_to(P))}
  for o in objs:bpy.data.objects.remove(o,do_unlink=True)
rows=[];names=['Female_Adult_04','Female_Adult_09','Male_Adult_04','Male_Adult_07']
for name in names:
 folder=p/'Avatars/Adults'/name;old=set(bpy.data.objects);bpy.ops.import_scene.fbx(filepath=str(folder/'Export'/f'{name}.fbx'),use_image_search=False);objs=set(bpy.data.objects)-old;r=next(o for o in objs if o.type=='ARMATURE');meshes=[o for o in objs if o.type=='MESH'];assert meshes
 for mesh in meshes:
  # Use the official color, tangent normal and alpha textures, avoiding
  # default FBX flat multiply (the original texture already stores color).
  for m in mesh.data.materials:
   if m is None:continue
   base=m.name.split('.')[0];prefix=base.split('_')[0];part=base.split('_')[-1];tex=folder/'Textures'/f'{prefix}_{part}_color.png';assert tex.exists(),str(tex)
   m.use_nodes=True;n=m.node_tree.nodes;n.clear();l=m.node_tree.links;out=n.new('ShaderNodeOutputMaterial');bs=n.new('ShaderNodeBsdfPrincipled');bs.inputs['Roughness'].default_value=.72 if part=='body' else .59;l.new(bs.outputs['BSDF'],out.inputs['Surface']);im=n.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(tex),check_existing=True);im.image.pack();l.new(im.outputs['Color'],bs.inputs['Base Color'])
   if part=='opacity':l.new(im.outputs['Alpha'],bs.inputs['Alpha']);m.surface_render_method='DITHERED'
   else:
    normal=folder/'Textures'/f'{prefix}_{part}_normal.png'
    if normal.exists():
     tx=n.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(normal),check_existing=True);tx.image.colorspace_settings.name='Non-Color';tx.image.pack();nm=n.new('ShaderNodeNormalMap');nm.inputs['Strength'].default_value=.63;l.new(tx.outputs['Color'],nm.inputs['Color']);l.new(nm.outputs['Normal'],bs.inputs['Normal'])
  mesh.animation_data_clear()
 r.animation_data_clear()
 for pose in ['neutral_01','relaxed_01']:
  motion=motions[('f' if name.startswith('Female') else 'm',pose)];r.location=motion['loc'];r.rotation_mode='QUATERNION';r.rotation_quaternion=motion['rot'];solved={}
  def solve(b):
   if b.name in solved:return solved[b.name]
   rest=b.bone.matrix_local.to_quaternion();inherited=solve(b.parent)@b.parent.bone.matrix_local.to_quaternion().inverted()@rest if b.parent else rest;desired=motion['bones'].get(b.name,inherited)
   b.rotation_mode='QUATERNION';b.rotation_quaternion=inherited.inverted()@desired;b.location=(0,0,0);b.scale=(1,1,1);solved[b.name]=desired;return desired
  for b in r.pose.bones:solve(b)
  bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();pel=np.array(r.matrix_world@r.pose.bones['Bip01 Pelvis'].head);allV=[];baked=[]
  for mesh in meshes:
   ev=mesh.evaluated_get(dg);new=bpy.data.meshes.new_from_object(ev,preserve_all_data_layers=True,depsgraph=dg);new.transform(ev.matrix_world);V=np.array([v.co for v in new.vertices]);allV.append(V);baked.append(new)
  V=np.concatenate(allV);floor=float(V[:,2].min());seat=(abs(V[:,0]-pel[0])<.19)&(V[:,1]>pel[1]-.15)&(V[:,1]<pel[1]+.25)&(V[:,2]<pel[2]-.045)&(V[:,2]>pel[2]-.35);assert seat.sum()>20,(name,pose,int(seat.sum()))
  contact=float(np.percentile(V[seat,2],7));height=contact-floor;assert .30<height<.68,(name,pose,height)
  # Origin directly below pelvis, floor at zero; known contact elevation
  # for placement on the measured coping. Model faces local -Y.
  offset=Vector((pel[0],pel[1],floor));col=bpy.data.collections.new(f'771 seated {name} {pose}');col.use_fake_user=True
  for i,me in enumerate(baked):
   from mathutils import Matrix
   me.transform(Matrix.Translation(-offset));obj=bpy.data.objects.new(col.name+f' textured mesh {i}',me);col.objects.link(obj)
  rows.append({'collection':col.name,'avatar':name,'pose':pose,'animationFrame':motion['frame'],'seatContactAboveFeetM':height,'geometryHeightM':float(V[:,2].max()-floor),'faces':sum(len(q.polygons) for q in baked),'sourceClip':motion['source'],'meshCount':len(baked)})
  print('771',rows[-1],flush=True)
 for obj in objs:bpy.data.objects.remove(obj,do_unlink=True)
# Library consists of reusable static seated templates; source rig assets
# remain separately preserved for future runtime animation.
bpy.context.preferences.filepaths.save_version=0;out=P/'seated-templates-771.blend';bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=True);rep={'templates':rows,'source':D['source'],'license':'MIT','attribution':'Copyright (c) 2020 Microsoft, Microsoft Rocketbox. MIT.','limits':'Actual retargeted seated animation frames, generic licensed avatars, not actual Shanghai residents. Static posed templates for visual validation; motion assets retained but walking runtime not implemented. Seat contact estimated from evaluated mesh.'};(P/'templates-771-public.json').write_text(json.dumps(rep,indent=2));print('saved',len(rows),out.stat().st_size,flush=True)

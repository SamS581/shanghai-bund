"""Compare fixed 3D textured piers on entirely withheld captures; no holdout
colors enter materials. Native texture only where multiple training images
agree; feathered support blends to untouched physical material.
"""
import bpy,json,math,sys,time,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_river_scene_448.py').read_text();exec(compile(src.split("qa=p/'river-scene-448'")[0],'shared_mode','exec'));exec(compile((p/'mode_physical_switch_504.py').read_text(),'optional_mode','exec'))
qdir=p/'pier-texture-546-qa';cases=[q for q in json.load(open(qdir/'cases-private.json')) if q['maskPixels']>500];f=json.load(open(p/'pier-surface-faces-543-private.json'));sel=[44,72,56]
mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True)
for o in bpy.data.objects:
 if o.name.startswith(('crowd CC0','scanned visitor','HSRD visitor','synthetic visitor')):o.hide_render=True
mats=[]
for idx in sel:
 a=f[idx];o=bpy.data.objects[a['object']];poly=o.data.polygons[a['face']];orig=poly.material_index;old=o.data.materials[orig];new=old.copy();new.name='546 observed pier face '+str(idx);n=new.node_tree.nodes;l=new.node_tree.links;bs=next(x for x in n if x.type=='BSDF_PRINCIPLED')
 if not o.data.uv_layers.get('Observed543'):
  active=o.data.uv_layers.active_index;old_render=next((v.name for v in o.data.uv_layers if v.active_render),None);o.data.uv_layers.new(name='Observed543');o.data.uv_layers.active_index=active
  if old_render:o.data.uv_layers[old_render].active_render=True
 uv=o.data.uv_layers['Observed543']
 for j,li in enumerate(poly.loop_indices):uv.data[li].uv=[(0,1),(1,1),(1,0),(0,0)][j]
 im=bpy.data.images.load(str(p/'pier-texture-543'/f'face-{idx:03d}-feather.png'));im.pack()
 u=n.new('ShaderNodeUVMap');u.uv_map='Observed543';t=n.new('ShaderNodeTexImage');t.image=im;t.extension='CLIP';l.new(u.outputs[0],t.inputs['Vector'])
 scale=n.new('ShaderNodeVectorMath');scale.operation='SCALE';scale.inputs['Scale'].default_value=1.45;l.new(t.outputs['Color'],scale.inputs[0]);mix=n.new('ShaderNodeMixRGB');mix.name='546 observed albedo blend';l.new(t.outputs['Alpha'],mix.inputs[0])
 if bs.inputs['Base Color'].is_linked:l.new(bs.inputs['Base Color'].links[0].from_socket,mix.inputs[1])
 else:mix.inputs[1].default_value=bs.inputs['Base Color'].default_value
 l.new(scale.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],bs.inputs['Base Color']);o.data.materials.append(new);mats.append((poly,orig,len(o.data.materials)-1))
s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=18;s.cycles.adaptive_threshold=.045;s.render.resolution_x=s.render.resolution_y=512;s.render.resolution_percentage=100;s.use_nodes=False
rep=[]
for q in cases:
 C=Vector(q['C']);R=Matrix(q['RworldToCamera']);cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*q['focalPx']/q['size'];cam.data.clip_end=5000
 for variant in ['baseline','candidate']:
  for po,orig,new in mats:po.material_index=new if variant=='candidate' else orig
  name=f"{q['index']}-{variant}.png";fout=qdir/name;s.render.filepath=str(fout);t=time.time();bpy.ops.render.render(write_still=True);assert fout.stat().st_size>10000;rep.append(dict(index=q['index'],variant=variant,actualRender=True,resolution=[512,512],seconds=time.time()-t));(qdir/'render-report.json').write_text(json.dumps(rep,indent=2));print(rep[-1],flush=True)

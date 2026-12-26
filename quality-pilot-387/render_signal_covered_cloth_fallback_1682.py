"""Use actual fabric source patch as coherent inferred fallback, avoiding
flat/ghost-shaped mask holes on construction-covered building. Valid
projective source textures, physical seam geometry and other materials
stay unchanged. Render current fixed comparisons."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';O=J/'signal-covered-cloth-1682';s=bpy.context.scene
rep=json.load(open(O/'cloth-fallback-public.json'));img=bpy.data.images.load(str(O/'actual-cloth-source65-tile-private.png'),check_existing=True)
changed=[]
for mat in bpy.data.materials:
 if not mat.name.startswith('1678 architecture 1665 ') or not any(k in mat.name for k in ('observed blue-gray construction fabric','construction fabric subtle horizontal seam')) or not mat.use_nodes:continue
 n=mat.node_tree.nodes;l=mat.node_tree.links
 pbr=n.get('Principled BSDF');out=next(x for x in n if x.bl_idname=='ShaderNodeOutputMaterial'and x.is_active_output)
 mix=out.inputs['Surface'].links[0].from_node
 if mix.bl_idname!='ShaderNodeMixShader':continue
 old=mix.inputs[1].links[0].from_socket
 g=n.new('ShaderNodeNewGeometry');v=n.new('ShaderNodeVectorMath');v.operation='MULTIPLY';v.inputs[1].default_value=(1/18,1/18,1/12);l.new(g.outputs['Position'],v.inputs[0]);tex=n.new('ShaderNodeTexImage');tex.name='1682 actual cloth tiled inferred fallback';tex.image=img;tex.extension='REPEAT';tex.projection='BOX';tex.projection_blend=.12;l.new(v.outputs[0],tex.inputs['Vector'])
 col=tex.outputs['Color']
 if 'seam' in mat.name:
  m=n.new('ShaderNodeMixRGB');m.blend_type='MULTIPLY';m.inputs[0].default_value=1.;m.inputs[2].default_value=(.82,.82,.82,1);l.new(col,m.inputs[1]);col=m.outputs[0]
 if pbr:
  for q in list(pbr.inputs['Base Color'].links):l.remove(q)
  l.new(col,pbr.inputs['Base Color'])
 e=n.new('ShaderNodeEmission');e.inputs['Strength'].default_value=1.;l.new(col,e.inputs['Color']);fallback=n.new('ShaderNodeMixShader');fallback.inputs[0].default_value=.78;l.new(old,fallback.inputs[1]);l.new(e.outputs[0],fallback.inputs[2]);l.remove(mix.inputs[1].links[0]);l.new(fallback.outputs[0],mix.inputs[1]);changed.append(mat.name)
rep['physicalFallbackMaterialNames']=changed;rep['radianceFallbackBlend']=.78;rep['views']=[]
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array([-25.,-2.,5.]);cam=s.camera
def world(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=10;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=True
for label,c in [('source65',C[65]),('source70',C[70]),('walk',c0)]:
 cam.location=world(c);cam.rotation_euler=(world(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/(label+'-cloth.png'));st=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'view':label,'seconds':time.time()-st});(O/'cloth-render-public.json').write_text(json.dumps(rep,indent=2))
s.render.use_persistent_data=False;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-west-cloth-fallback-1682.blend'))

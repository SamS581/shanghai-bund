"""Correct black unsupported upper promenade material and use licensed granite
microtexture without perturbing measured geometry, rail, or city context."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-ground-fallback-actual-1668'
s=bpy.context.scene
ob=bpy.data.objects['1656 upper path scoped to fitted landward edge'];m=ob.data.materials[0]
n=m.node_tree.nodes;l=m.node_tree.links;orig=n['Image Texture'];oldmix=n['Mix (Legacy)'];pbr=n['Principled BSDF'];em=n['Emission'];sh=n['Mix Shader']
# A black RGB value in transparent source pixels was wired directly to
# Principled BSDF even when source alpha was 0. Retain source only where
# supported, blend smoothly with measured broad colors and physical grain.
uv=n['Texture Coordinate'];fb=n.new('ShaderNodeTexImage');fb.name='1668 broad observed-class color and bounded inferred fill';fb.image=bpy.data.images.load(str(O/'broad-stone-color-inferred-private.png'),check_existing=True);fb.extension='EXTEND';l.new(uv.outputs['UV'],fb.inputs['Vector'])
a=n.new('ShaderNodeMath');a.operation='MULTIPLY';a.inputs[1].default_value=.60;l.new(orig.outputs['Alpha'],a.inputs[0])
blend=n.new('ShaderNodeMixRGB');blend.name='1668 alpha gated source radiance candidate';l.new(a.outputs[0],blend.inputs[0]);l.new(fb.outputs['Color'],blend.inputs[1]);l.new(orig.outputs['Color'],blend.inputs[2])
# 0.4m repeat using measured UV chart dimensions; use only the granite
# microstructure, never the external slab-joint layout.
scale=n.new('ShaderNodeVectorMath');scale.operation='MULTIPLY';scale.inputs[1].default_value=(40.,844.125,1.);l.new(uv.outputs['UV'],scale.inputs[0])
g=n.new('ShaderNodeTexImage');g.name='1668 licensed granite micrograin';g.image=bpy.data.images.load(str(O/'licensed-granite-micrograin.png'),check_existing=True);g.image.colorspace_settings.name='Non-Color';g.extension='REPEAT';l.new(scale.outputs['Vector'],g.inputs['Vector'])
f=n.new('ShaderNodeMath');f.operation='MULTIPLY_ADD';f.inputs[1].default_value=.65;f.inputs[2].default_value=.54;l.new(g.outputs['Color'],f.inputs[0])
grain=n.new('ShaderNodeMixRGB');grain.blend_type='MULTIPLY';grain.inputs[0].default_value=1.;l.new(blend.outputs[0],grain.inputs[1]);l.new(f.outputs[0],grain.inputs[2])
for x in list(oldmix.inputs[1].links):l.remove(x)
l.new(grain.outputs[0],oldmix.inputs[1])
# Dusk color atlas is baked radiance. Keep modest shared radiance blend
# independent of support so black fallback cannot return, preserve physical
# BSDF response and actual joints. Day/night require separate physical setup.
for x in list(sh.inputs[0].links):l.remove(x)
sh.inputs[0].default_value=.62;em.inputs['Strength'].default_value=.92
pbr.inputs['Roughness'].default_value=.76
normal=n.new('ShaderNodeBump');normal.name='1668 granite microscopic relief';normal.inputs['Distance'].default_value=.0012;normal.inputs['Strength'].default_value=.37;l.new(g.outputs['Color'],normal.inputs['Height']);l.new(n['Bump.001'].outputs['Normal'],normal.inputs['Normal'])
for x in list(pbr.inputs['Normal'].links):l.remove(x)
l.new(normal.outputs['Normal'],pbr.inputs['Normal'])
# actual same geometry and fixed cameras
cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c=np.array(cfg['actualWalkingHeightCameraXYZ']);t=np.array(cfg['targetXYZ']);cam=s.camera
def world(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
cases={'same-eye':(c,t),'translated-eye':(c+[-.45,0,-4.],t+[-.45,0,-4.]),'west-eye':(c,c+[-25,-2,5])}
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=100;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24.
s.cycles.samples=12;s.cycles.adaptive_threshold=.13;s.cycles.use_denoising=False;s.render.use_persistent_data=False
rep=json.load(open(O/'ground-fallback-public.json'));rep.update({'preservedUpperGeometryTriangles':len(ob.data.polygons),'sourceAlphaMultiply':.60,'sharedDuskRadianceBlend':.62,'views':[]})
for label,(cc,tt) in cases.items():
 cam.location=world(cc);cam.rotation_euler=(world(tt)-cam.location).to_track_quat('-Z','Y').to_euler()
 s.render.filepath=str(O/(label+'-dusk.png'));st=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'name':label,'renderSeconds':time.time()-st})
 (O/'ground-fallback-public.json').write_text(json.dumps(rep,indent=2))
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-ground-fallback-1668.blend'))

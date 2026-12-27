"""Physically shaded CC0 stone plus low-frequency source-inspired variation,
and a separately switchable source-observed dusk layer. Inferred fill explicit."""
import bpy,numpy as np,json
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';ob=bpy.data.objects['1990 lower plaza calibrated observed surface'];m=bpy.data.materials['1990 lower plaza CC0 scanned PBR pavers'].copy();m.name='1990 lower plaza scanned and observed dusk hybrid';m.use_fake_user=True;ob.data.materials[0]=m;n=m.node_tree.nodes;L=m.node_tree.links;b=next(t for t in n if t.type=='BSDF_PRINCIPLED')
# Broad normalized surface color variability from source; unknown inferred.
uv=n.new('ShaderNodeUVMap');uv.uv_map='Current terrain XZ native atlas';broad=n.new('ShaderNodeTexImage');broad.name='Source-inspired broad variation';broad.image=bpy.data.images.load(str(O/'lower-plaza-broad-modulation-private.png'));broad.image.colorspace_settings.name='Non-Color';broad.extension='EXTEND';L.new(uv.outputs[0],broad.inputs['Vector'])
scale=n.new('ShaderNodeVectorMath');scale.operation='SCALE';L.new(broad.outputs['Color'],scale.inputs[0]);scale.inputs['Scale'].default_value=2.;mul=n.new('ShaderNodeVectorMath');mul.operation='MULTIPLY';old=b.inputs['Base Color'].links[0].from_socket;L.new(old,mul.inputs[0]);L.new(scale.outputs[0],mul.inputs[1]);L.new(mul.outputs['Vector'],b.inputs['Base Color'])
# Optional observed recorded color for dusk only. It represents appearance,
# not calibrated physical albedo, and remains transparent where uncorroborated.
tex=n.new('ShaderNodeTexImage');tex.name='Native observed dusk only';tex.image=bpy.data.images['lower-plaza-actual-observed-private.png'];tex.extension='CLIP';L.new(uv.outputs[0],tex.inputs['Vector']);em=n.new('ShaderNodeEmission');L.new(tex.outputs[0],em.inputs[0]);a=n.new('ShaderNodeMath');a.operation='MULTIPLY';L.new(tex.outputs['Alpha'],a.inputs[0]);a.name='Dusk photo mix amount';a.inputs[1].default_value=.62
mix=n.new('ShaderNodeMixShader');L.new(a.outputs[0],mix.inputs[0]);L.new(b.outputs[0],mix.inputs[1]);L.new(em.outputs[0],mix.inputs[2])
# Fade overlay edge to existing stone to avoid abrupt seams.
edge=n.new('ShaderNodeTexImage');edge.name='Ground perimeter fade';edge.image=bpy.data.images.load(str(O/'lower-plaza-perimeter-alpha-private.png'));edge.image.colorspace_settings.name='Non-Color';edge.extension='CLIP';L.new(uv.outputs[0],edge.inputs['Vector'])
tr=n.new('ShaderNodeBsdfTransparent');blend=n.new('ShaderNodeMixShader');L.new(edge.outputs['Color'],blend.inputs[0]);L.new(tr.outputs[0],blend.inputs[1]);L.new(mix.outputs[0],blend.inputs[2]);out=next(t for t in n if t.type=='OUTPUT_MATERIAL');L.new(blend.outputs[0],out.inputs['Surface'])
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-lower-plaza-hybrid-1990-trial.blend'))
(O/'lower-plaza-hybrid-build-public.json').write_text(json.dumps({'limits':'CC0 physical scan plus inferred low-frequency color derived from training; corroborated observed dusk only as optional alpha-weighted appearance. 0.45m perimeter fade and original physical terrain unchanged. Day/night disable direct dusk appearance.','duskObservedMix':.62,'perimeterFadeM':.45,'scanSource':'https://polyhaven.com/a/pavement_01','license':'CC0'},indent=2))

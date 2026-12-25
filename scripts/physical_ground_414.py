"""Blend actual corroborated photographic pavement with physical PBR surfaces.
Only approximate diffuse reflectance: no baked photos in emissive material.
Preserve measured joints/stripe pattern in unsupported regions and PBR normals."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';assets=Path.cwd()/'release382/Full-scene'
mf=json.load(open(assets/'scene-manifest.json'));details=mf['nativePavingDetail'].copy()
for t in ['08','09']:
 r=json.load(open(p/'ground-detail-414'/f'{t}-report.json'));details.append({'tile':'tile-'+t,'file':str(p/'ground-detail-414'/f'{t}-paving-15mm-sharp.png'),'boundsXZ':r['boundsXZ'],'observedAreaM2':r['observedAreaM2']})
photos={q['tile']:q for q in mf['coherentPavement']['tiles']};native={q['tile']:q for q in details}
def photo_layer(o,bs,path,uv,weight,bright):
 m=o.data.materials[0];n=m.node_tree.nodes;l=m.node_tree.links
 t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(path),check_existing=True);t.extension='CLIP';t.interpolation='Linear';u=n.new('ShaderNodeUVMap');u.uv_map=uv;l.new(u.outputs[0],t.inputs['Vector'])
 # Radiance to approximate diffuse reflectance: bounded brightness scale.
 b=n.new('ShaderNodeVectorMath');b.operation='SCALE';b.inputs['Scale'].default_value=bright;l.new(t.outputs['Color'],b.inputs[0])
 w=n.new('ShaderNodeMath');w.operation='MULTIPLY';w.inputs[1].default_value=weight;l.new(t.outputs['Alpha'],w.inputs[0]);mix=n.new('ShaderNodeMixRGB');l.new(w.outputs[0],mix.inputs[0]);l.new(bs.inputs['Base Color'].links[0].from_socket,mix.inputs[1]);l.new(b.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],bs.inputs['Base Color'])
report=[]
for o in bpy.data.objects:
 if not o.name.startswith('photographic paving band '):continue
 tile=o.name.split()[-1];src=photos.get(tile)
 if not src:continue
 m=o.data.materials[0];bs=m.node_tree.nodes.get('Principled BSDF');photo_layer(o,bs,assets/src['file'],'UVMap',.50,1.12)
 row={'tile':tile,'coherentAtlas':True}
 if tile in native:
  q=native[tile];x0,z0,x1,z1=q['boundsXZ'];u=o.data.uv_layers.new(name='MeasuredGrainUV')
  for li in o.data.loops:
   x,y,z=o.data.vertices[li.vertex_index].co;u.data[li.index].uv=((x-x0)/(x1-x0),1-(-y-z0)/(z1-z0))
  photo_layer(o,bs,assets/q['file'],'MeasuredGrainUV',.82,1.12);row['observedNativeAreaM2']=q['observedAreaM2']
 report.append(row)
(p/'physical-ground-414-report.json').write_text(json.dumps({'tiles':report,'limits':'Diffuse photographic color from dusk training, physically lit at all times. Not independently recovered albedo; physical PBR detail preserved.'},indent=2))

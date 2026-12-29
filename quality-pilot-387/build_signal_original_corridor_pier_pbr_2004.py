"""Optional physically shaded mineral detail on inferred northern stone piers.
CC0 Poly Haven Granite Tile 03 by Charlotte Baglioni: 1.8 m scan width.
The real pier front was occluded in capture; this is a source-consistent
material analogy, not a recovered exact site texture or surveyed geometry.
"""
import bpy,json,hashlib
from pathlib import Path
R=Path.cwd()/'restore/stone-source'
def build():
 D=json.load(open(R/'granite-tile-03-verified.json'));files={q['channel']:q for q in D};images={}
 for k,q in files.items():
  p=R/q['filename'];assert p.stat().st_size==q['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==q['sha256'];im=bpy.data.images.load(str(p),check_existing=True);im.pack();im.colorspace_settings.name='sRGB' if k=='Diffuse' else 'Non-Color';images[k]=im
 mats=[m for m in bpy.data.materials if m.name.startswith('2004 sixth corridor measured pier limestone appearance') and m.use_nodes];assert len(mats)==1
 count=0
 for m in mats:
  N,L=m.node_tree.nodes,m.node_tree.links;P=next(n for n in N if n.type=='BSDF_PRINCIPLED');original=P.inputs['Base Color'].links[0].from_socket;T=N.new('ShaderNodeTexCoord');M=N.new('ShaderNodeVectorMath');M.operation='SCALE';M.inputs['Scale'].default_value=1./1.8;L.new(T.outputs['Object'],M.inputs[0]);tex={}
  for k,im in images.items():
   t=N.new('ShaderNodeTexImage');t.image=im;t.projection='BOX';t.projection_blend=.17;t.extension='REPEAT';L.new(M.outputs[0],t.inputs['Vector']);tex[k]=t
  gray=N.new('ShaderNodeRGBToBW');L.new(tex['Diffuse'].outputs['Color'],gray.inputs[0]);r=N.new('ShaderNodeMapRange');r.clamp=True;r.inputs['From Min'].default_value=.04;r.inputs['From Max'].default_value=.24;r.inputs['To Min'].default_value=.25;r.inputs['To Max'].default_value=.54;L.new(gray.outputs[0],r.inputs['Value']);mix=N.new('ShaderNodeMixRGB');mix.inputs[0].default_value=.65;L.new(original,mix.inputs[1]);L.new(r.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],P.inputs['Base Color'])
  rough=N.new('ShaderNodeMapRange');rough.clamp=True;rough.inputs['From Min'].default_value=0.;rough.inputs['From Max'].default_value=1.;rough.inputs['To Min'].default_value=.61;rough.inputs['To Max'].default_value=.88;L.new(tex['Rough'].outputs['Color'],rough.inputs['Value']);L.new(rough.outputs[0],P.inputs['Roughness']);b=N.new('ShaderNodeBump');b.inputs['Strength'].default_value=.24;b.inputs['Distance'].default_value=.006;L.new(tex['Displacement'].outputs['Color'],b.inputs['Height']);L.new(b.outputs['Normal'],P.inputs['Normal']);count+=1
 objs=[o for o in bpy.context.scene.objects if o.type=='MESH' and any(s.material in mats for s in o.material_slots)];bpy.context.view_layer.update();return dict(materials=count,objects=len(objs),textureWidthM=1.8,textureResolution=[2048,2048],source='Poly Haven Granite Tile 03 by Charlotte Baglioni, CC0, https://polyhaven.com/a/granite_tile_03',limits='Physically shaded texture analogy for stone fronts occluded in training images. Gray remap onto approximate existing stone color; original pier shape/joints untouched. Not exact recovered site reflectance. Visual comparison required.')

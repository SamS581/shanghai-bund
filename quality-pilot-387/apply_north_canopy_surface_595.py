"""Replace failed smooth opacity core with actual native photographic
radiance on 3D surface facets. Unsupported faces are transparent, including
their shadows. Existing physical botanical foliage remains."""
import bpy,numpy as np,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';q=p/'north-canopy-594';r=json.load(open(q/'bake-report-private.json'));D=np.load(q/'assignment-private.npz')
o=bpy.data.objects['590 northern mature foliage opacity core'];me=o.data
assert len(me.polygons)==r['faces'],(len(me.polygons),r['faces'])
W,H=r['atlasSize'];T=r['tileSize'];pad=r['padding'];cols=r['cols'];step=T+2*pad
uv=me.uv_layers.new(name='594 actual foliage face atlas')
for i,poly in enumerate(me.polygons):
 assert len(poly.loop_indices)==4
 c=i%cols;rr=i//cols;u0=(c*step+pad+.5)/W;u1=(c*step+pad+T-.5)/W;v0=1-(rr*step+pad+T-.5)/H;v1=1-(rr*step+pad+.5)/H
 for li,xy in zip(poly.loop_indices,[(u0,v0),(u1,v0),(u1,v1),(u0,v1)]):uv.data[li].uv=xy
ma=bpy.data.materials.new('595 actual masked 3D foliage surface');ma.use_nodes=True;N=ma.node_tree.nodes;L=ma.node_tree.links;bs=N.get('Principled BSDF');output=N.get('Material Output');image=N.new('ShaderNodeTexImage');image.image=bpy.data.images.load(str(q/'canopy-native-radiance-atlas.png'));image.image.pack();image.interpolation='Linear';image.extension='CLIP'
uvn=N.new('ShaderNodeUVMap');uvn.uv_map=uv.name;L.new(uvn.outputs['UV'],image.inputs['Vector'])
scale=N.new('ShaderNodeMixRGB');scale.blend_type='MULTIPLY';scale.inputs[0].default_value=1.;L.new(image.outputs['Color'],scale.inputs[1]);scale.inputs[2].default_value=(6.,6.,6.,1.);blend=N.new('ShaderNodeMixRGB');blend.inputs[0].default_value=.7;blend.inputs[1].default_value=(.025,.065,.012,1.);L.new(scale.outputs[0],blend.inputs[2]);L.new(blend.outputs[0],bs.inputs['Base Color']);bs.inputs['Roughness'].default_value=.86
# Use actual sampled radiance at dusk, physical shaded texture for day/night.
em=N.new('ShaderNodeEmission');L.new(image.outputs['Color'],em.inputs[0]);em.inputs['Strength'].default_value=1.;toggle=N.new('ShaderNodeValue');toggle.name='595 native foliage dusk radiance toggle';toggle.outputs[0].default_value=0.;mix=N.new('ShaderNodeMixShader');L.new(toggle.outputs[0],mix.inputs[0]);L.new(bs.outputs[0],mix.inputs[1]);L.new(em.outputs[0],mix.inputs[2])
tr=N.new('ShaderNodeBsdfTransparent');alpha=N.new('ShaderNodeMath');alpha.operation='MULTIPLY';L.new(image.outputs['Alpha'],alpha.inputs[0]);alpha.inputs[1].default_value=.94;final=N.new('ShaderNodeMixShader');L.new(alpha.outputs[0],final.inputs[0]);L.new(tr.outputs[0],final.inputs[1]);L.new(mix.outputs[0],final.inputs[2]);L.new(final.outputs[0],output.inputs['Surface'])
me.materials.clear();me.materials.append(ma)
rep={'faces':len(me.polygons),'assignedFaces':r['assignedFaces'],'sourceTexels':r['sourceNativeTexelsResampled'],'limits':'Actual supported face color, unsupported face/pixel transparent, underlying surface inferred; outer botanical geometry remains. Must validate actual view and ensure no smooth blob artifacts.'};(q/'scene-report-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-595-north-canopy-textured-candidate.blend'))

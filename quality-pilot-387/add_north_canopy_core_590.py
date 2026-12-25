"""Add approximate dark inner foliage geometry inside observed northern
canopy neighborhoods. The real 3D CC0 branch/leaf instances remain visible
outside the core; no solid sky occluder beyond measured 3D support."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';q=p/'north-canopy-589';D=np.load(q/'canopy-core-private.npz');V=D['vertices'];F=D['quads'];R=D['observedRGB']
E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);margin=np.interp(V[:,2],E[:,0],E[:,1])+np.interp(V[:,2],E[:,0],E[:,2])-V[:,0]
assert margin.min()>.20,margin.min()
B=V[:,[0,2,1]].copy();B[:,1]*=-1
me=bpy.data.meshes.new('590 observed-neighborhood irregular foliage core');me.from_pydata(B.tolist(),[],F.tolist());me.update();o=bpy.data.objects.new('590 northern mature foliage opacity core',me);bpy.context.collection.objects.link(o)
# Mesh color is observed radiance; convert sRGB samples to linear RGB explicitly.
linear=np.where(R<=.04045,R/12.92,((R+.055)/1.055)**2.4);RGBA=np.c_[linear,np.ones(len(V))].astype('f4')
att=me.color_attributes.new(name='ObservedFoliageRGBLinear',type='FLOAT_COLOR',domain='POINT');att.data.foreach_set('color',RGBA.ravel())
for poly in me.polygons:poly.use_smooth=True
ma=bpy.data.materials.new('590 dark evergreen core observed dusk radiance');ma.use_nodes=True;N=ma.node_tree.nodes;L=ma.node_tree.links;bs=N.get('Principled BSDF');output=N.get('Material Output');attr=N.new('ShaderNodeVertexColor');attr.layer_name='ObservedFoliageRGBLinear';scale=N.new('ShaderNodeMixRGB');scale.blend_type='MULTIPLY';scale.inputs[0].default_value=1.;L.new(attr.outputs['Color'],scale.inputs[1]);scale.inputs[2].default_value=(6.,6.,6.,1.);use=N.new('ShaderNodeMixRGB');use.inputs[0].default_value=.62;use.inputs[1].default_value=(.035,.075,.016,1.);L.new(scale.outputs[0],use.inputs[2]);L.new(use.outputs[0],bs.inputs['Base Color']);bs.inputs['Roughness'].default_value=.94
noise=N.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=19;noise.inputs['Detail'].default_value=2;noise.inputs['Roughness'].default_value=.72;geo=N.new('ShaderNodeNewGeometry');L.new(geo.outputs['Position'],noise.inputs['Vector']);bump=N.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.3;bump.inputs['Distance'].default_value=.03;L.new(noise.outputs['Fac'],bump.inputs['Height']);L.new(bump.outputs[0],bs.inputs['Normal'])
em=N.new('ShaderNodeEmission');L.new(attr.outputs['Color'],em.inputs[0]);em.inputs['Strength'].default_value=1.;toggle=N.new('ShaderNodeValue');toggle.name='590 dusk foliage core observed toggle';toggle.outputs[0].default_value=0.;mix=N.new('ShaderNodeMixShader');L.new(toggle.outputs[0],mix.inputs[0]);L.new(bs.outputs[0],mix.inputs[1]);L.new(em.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],output.inputs['Surface']);me.materials.append(ma)
report={'vertices':len(V),'quads':len(F),'minimumWestOfWalkingEnvelopeM':float(margin.min()),'duskObservedRadianceMix':.50,'limits':'Dense dark core bounded by observed depth neighborhoods only; PBR/observed dusk blended. Actual botanical leaf/branch instances remain on surface; core mesh may have synthetic visible artifacts, evaluate.'};(q/'applied-report-public.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-590-north-canopy-core-candidate.blend'))

"""Common fixed skyline geometry in alternate physical lighting modes. Day
uses bounded source-supported facade patches and explicitly inferred diffuse
base. Night is an unlit neutral silhouette hypothesis, not a dusk glow or
invented window lighting. Keep existing city fixtures and emissive landmarks."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(mode,dayHaze=False):
 assert mode in ('day','night')
 D=json.load(open(R/'northern-wide-multiview-landmark-mesh-private.json'));V=np.asarray(D['vertices']);m=bpy.data.meshes.new('2004 north independently supported photographic surfaces '+mode);m.from_pydata(V.tolist(),[],D['faces']);m.update();o=bpy.data.objects.new(m.name,m);bpy.context.collection.objects.link(o)
 uv=m.uv_layers.new(name='physical source UV');T=np.asarray(D['uv'])
 for p in m.polygons:
  for li in p.loop_indices:uv.data[li].uv=T[m.loops[li].vertex_index]
 mat=bpy.data.materials.new('2004 north supported skyline diffuse '+mode);mat.use_nodes=True;nt=mat.node_tree;P=nt.nodes.get('Principled BSDF');P.inputs['Roughness'].default_value=.65;P.inputs['Metallic'].default_value=.04;P.inputs['Emission Strength'].default_value=0.
 if mode=='day':
  tex=bpy.data.images.load(str(R/'northern-day-contiguous-material-atlas-private.jpg'),check_existing=True);tex.pack();U=nt.nodes.new('ShaderNodeUVMap');U.uv_map=uv.name;t=nt.nodes.new('ShaderNodeTexImage');t.image=tex;t.extension='CLIP';nt.links.new(U.outputs['UV'],t.inputs['Vector']);nt.links.new(t.outputs['Color'],P.inputs['Base Color'])
 else:
  # No inherited dusk emission. Approximate reflectance only; existing
  # confirmed illuminated landmarks and modeled window lights remain.
  P.inputs['Base Color'].default_value=(.17,.18,.19,1.)
 if mode=='day' and dayHaze:
  # Approximate single-scattering aerial path radiance for distant skyline.
  # The geometry is fixed; this is atmospheric appearance, not emissive
  # windows or a reused dusk illumination texture. Restrict to day.
  out=nt.nodes.get('Material Output');cam=nt.nodes.new('ShaderNodeCameraData');mul=nt.nodes.new('ShaderNodeMath');mul.operation='MULTIPLY';mul.inputs[1].default_value=-.00022;nt.links.new(cam.outputs['View Distance'],mul.inputs[0]);exp=nt.nodes.new('ShaderNodeMath');exp.operation='EXPONENT';nt.links.new(mul.outputs[0],exp.inputs[0]);one=nt.nodes.new('ShaderNodeMath');one.operation='SUBTRACT';one.inputs[0].default_value=1.;nt.links.new(exp.outputs[0],one.inputs[1]);em=nt.nodes.new('ShaderNodeEmission');em.inputs['Color'].default_value=(.43,.47,.51,1.);em.inputs['Strength'].default_value=.8;mix=nt.nodes.new('ShaderNodeMixShader');nt.links.new(one.outputs[0],mix.inputs[0]);nt.links.new(P.outputs[0],mix.inputs[1]);nt.links.new(em.outputs[0],mix.inputs[2]);nt.links.new(mix.outputs[0],out.inputs['Surface'])
 m.materials.append(mat)
 return dict(mode=mode,vertices=len(V),faces=len(D['faces']),sameGeometry=True,actualDaySourcePatches=mode=='day',surfaceEmission=False,dayAerialPathApproximation=bool(dayHaze),limits='Day material locally source-supported; distant unobserved facades inferred. Night material is an unlit silhouette hypothesis.')

"""Reversible exact existing No14 front material camera-only source layer.
No geometry/occluder/light/day/night changes. Original shader remains input.
Direct image appearance is not albedo or real light."""
import bpy,hashlib,json
from pathlib import Path
P=Path.cwd()
def build():
 f=P/'no14-direct-observed-dusk-candidate-private.png'
 assert hashlib.sha256(f.read_bytes()).hexdigest()=='0d032e5961c970922408d3f1500b3834b5a7cc8b462626f5af0ea49968cb9aa9'
 G=json.load((P/'no14-direct-dusk-held-validation-private.json').open());assert G['passSourceAppearance']
 im=bpy.data.images.load(str(f),check_existing=True);im.pack()
 done=[]
 for name in ('700 actual front stone','700 physical trim actual front','700 actual front glazing'):
  mat=bpy.data.materials[name];N=mat.node_tree.nodes;L=mat.node_tree.links;out=N['Material Output'];assert len(out.inputs['Surface'].links)==1
  old=out.inputs['Surface'].links[0].from_socket;assert old.node.name=='Mix Shader.002'
  coord=N['Combine XYZ'];dusk=N['700 observed dusk'];assert abs(dusk.outputs[0].default_value-.92)<1e-5
  # Add final camera-only layer, preserve original surface for all other rays and
  # exact original day/night when the existing observed dusk control is zero.
  tex=N.new('ShaderNodeTexImage');tex.name='CP1342 direct observed dusk';tex.image=im;tex.extension='CLIP';L.new(coord.outputs['Vector'],tex.inputs['Vector'])
  lp=N.new('ShaderNodeLightPath');a=N.new('ShaderNodeMath');a.operation='MULTIPLY';L.new(tex.outputs['Alpha'],a.inputs[0]);L.new(dusk.outputs[0],a.inputs[1])
  g=N.new('ShaderNodeMath');g.operation='MULTIPLY';L.new(a.outputs[0],g.inputs[0]);L.new(lp.outputs['Is Camera Ray'],g.inputs[1])
  e=N.new('ShaderNodeEmission');L.new(tex.outputs['Color'],e.inputs['Color']);mix=N.new('ShaderNodeMixShader')
  L.new(old,mix.inputs[1]);L.new(e.outputs[0],mix.inputs[2]);L.new(g.outputs[0],mix.inputs[0]);L.new(mix.outputs[0],out.inputs['Surface'])
  done.append(dict(material=name,oldSurface=old.node.name,cameraOnly=True,dayNightWeightWhenDuskZero=0,sourceImage=im.name))
 return dict(materials=done,geometryChanged=False,lightsChanged=False,limits='Retains prior original surface for all noncamera rays and dusk-zero modes. Strict direct observed source appearance is not real albedo/emission.')

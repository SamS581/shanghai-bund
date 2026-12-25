"""Restore visible dark cable bodies with restrained reflective finish and
add block joints to observed existing granite curb. No change to geometry."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
ma=bpy.data.materials['555 galvanized tension cable'];bs=ma.node_tree.nodes.get('Principled BSDF')
bs.inputs['Base Color'].default_value=(.045,.050,.054,1);bs.inputs['Metallic'].default_value=.62;bs.inputs['Roughness'].default_value=.34
ma=bpy.data.materials['physical rail native granite curb'];n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');old=bs.inputs['Base Color'].links[0].from_socket
def math(op,a,b=None):
 t=n.new('ShaderNodeMath');t.operation=op
 for i,k in enumerate([a,b]):
  if k is None:continue
  if isinstance(k,(int,float)):t.inputs[i].default_value=k
  else:l.new(k,t.inputs[i])
 return t.outputs[0]
g=n.new('ShaderNodeNewGeometry');s=n.new('ShaderNodeSeparateXYZ');l.new(g.outputs['Position'],s.inputs[0]);v=math('DIVIDE',s.outputs['Y'],.64);f=math('FRACT',v);distance=math('MINIMUM',f,math('SUBTRACT',1.,f))
# Narrow dark seams across repeat granite blocks, 9mm core, 5mm transition.
q=n.new('ShaderNodeMapRange');q.clamp=True;q.inputs['From Min'].default_value=.006/.64;q.inputs['From Max'].default_value=.014/.64;q.inputs['To Min'].default_value=1.;q.inputs['To Max'].default_value=0.;l.new(distance,q.inputs[0])
fac=math('MULTIPLY',q.outputs[0],.73);mix=n.new('ShaderNodeMixRGB');mix.name='558 granite curb mortar joints';l.new(fac,mix.inputs[0]);l.new(old,mix.inputs[1]);mix.inputs[2].default_value=(.035,.030,.026,1);l.new(mix.outputs[0],bs.inputs['Base Color'])
b=n.new('ShaderNodeBump');b.inputs['Strength'].default_value=.55;b.inputs['Distance'].default_value=.006;b.invert=True;l.new(q.outputs[0],b.inputs['Height'])
if bs.inputs['Normal'].is_linked:l.new(bs.inputs['Normal'].links[0].from_socket,b.inputs['Normal'])
l.new(b.outputs['Normal'],bs.inputs['Normal'])
rep={'cableBaseColorLinear':[.045,.050,.054],'cableMetallic':.62,'cableRoughness':.34,'curbJointPitchM':.64,'curbJointDarkCoreWidthM':.012,'limits':'Based on recurrent native rail appearance: dark cable bodies with metal highlights, approximate block spacing, no calibrated BRDF or precise individual joint survey.'}
(p/'rail-materials-558-report.json').write_text(json.dumps(rep,indent=2));bpy.context.scene.render.use_persistent_data=False;bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-558-rail-profile-candidate.blend'))

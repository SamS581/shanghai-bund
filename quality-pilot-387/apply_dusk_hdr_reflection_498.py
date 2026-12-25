"""Trial restoring clipped highlight radiance of the measured dusk skyline
in glossy secondary rays. Uses existing observed per-surface color only; no
camera-specific reflection decal or generated reflection texture. Secondary
HDR radiance is an estimate, not a physically measured calibrated lightfield.
Direct camera shading and physical water normal/roughness remain unchanged."""
import bpy
from pathlib import Path
targets=[]
for ma in bpy.data.materials:
 if not ma.use_nodes or not ma.name.startswith('407 east dusk measured '):continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF')
 if not bs or not bs.inputs['Base Color'].links:continue
 col=bs.inputs['Base Color'].links[0].from_socket
 sep=n.new('ShaderNodeSeparateColor');sep.mode='RGB';l.new(col,sep.inputs[0])
 def mathnode(op,a,b):
  m=n.new('ShaderNodeMath');m.operation=op
  for i,x in enumerate((a,b)):
   if isinstance(x,(int,float)):m.inputs[i].default_value=x
   else:l.new(x,m.inputs[i])
  return m.outputs[0]
 mx=mathnode('MAXIMUM',mathnode('MAXIMUM',sep.outputs[0],sep.outputs[1]),sep.outputs[2])
 mn=mathnode('MINIMUM',mathnode('MINIMUM',sep.outputs[0],sep.outputs[1]),sep.outputs[2])
 sat=mathnode('SUBTRACT',mx,mn)
 def remap(s,a,b):
  r=n.new('ShaderNodeMapRange');r.clamp=True;r.inputs['From Min'].default_value=a;r.inputs['From Max'].default_value=b;l.new(s,r.inputs['Value']);return r.outputs[0]
 high=remap(mx,.28,.75);colorful=remap(sat,.10,.47)
 gate=mathnode('MULTIPLY',high,mathnode('MAXIMUM',colorful,.28))
 path=n.new('ShaderNodeLightPath');g=mathnode('MULTIPLY',path.outputs['Is Glossy Ray'],gate)
 strength=n.new('ShaderNodeMath');strength.name='Estimated reflected HDR intensity 498';strength.operation='MULTIPLY';strength.inputs[1].default_value=3.3;l.new(g,strength.inputs[0]);l.new(strength.outputs[0],bs.inputs['Emission Strength']);l.new(col,bs.inputs['Emission Color']);targets.append(strength)
print('trained color HDR reflection material targets',len(targets),flush=True)

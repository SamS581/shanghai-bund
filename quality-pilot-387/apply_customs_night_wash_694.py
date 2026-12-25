"""Bound unobserved night illumination to a muted architectural wash.
Keep measured night textures and their mode switch unchanged. Height-based
falloff approximates facade uplights, not claimed to be measured lighting."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';rows=[]
for ma in bpy.data.materials:
 if not ma.use_nodes:continue
 n=ma.node_tree.nodes;l=ma.node_tree.links
 for prefix in ('679','687'):
  q=n.get(prefix+' inferred night wash')
  if not q or q.get('nightWeight',0)<.05:continue
  bs=next((v for v in n if v.type=='BSDF_PRINCIPLED'),None)
  if not bs:continue
  old=q['nightWeight'];q['nightWeight']=.18 if prefix=='679' else .24
  bs.inputs['Emission Color'].default_value=(.40,.20,.075,1)
  def f(op,a,b):
   v=n.new('ShaderNodeMath');v.operation=op
   for i,x in enumerate((a,b)):
    if isinstance(x,(int,float)):v.inputs[i].default_value=x
    else:l.new(x,v.inputs[i])
   return v.outputs[0]
  geo=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);z=sep.outputs['Z']
  # Soft upper-cornice wash; avoid flat, luminous brown/orange walls.
  top=28.5 if prefix=='679' else 34.2
  weight=f('ADD',.18,f('MULTIPLY',.82,f('EXPONENT',f('MULTIPLY',-0.18,f('ABSOLUTE',f('SUBTRACT',z,top),0)),0)))
  l.new(f('MULTIPLY',q.outputs[0],weight),bs.inputs['Emission Strength'])
  rows.append({'material':ma.name,'oldPeak':old,'newPeak':q['nightWeight']})
(p/'customs-side-672/night-wash-694-public.json').write_text(json.dumps({'materials':rows,'limits':'Inferred wash only; actual front night source is unchanged. No unseen wall light measurement.'},indent=2))
print('694',len(rows),'materials',flush=True)

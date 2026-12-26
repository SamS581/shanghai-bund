"""Source-observed dusk lamp diffuser radiance variation on the physical
mesh. Actual large training lamp has yellow lower lens and white upper
core. Keep original world lights unchanged and restore alternate modes.
This is an inferred material model, not measured lamp intensity."""
import bpy,json,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';mats={}
for o in bpy.data.objects:
 if o.type!='MESH' or not o.name.startswith('luminous lamp shade') or not o.data.materials:continue
 ma=o.data.materials[0]
 if ma and ma.use_nodes:mats[ma.name]=ma
rows=[]
for ma in mats.values():
 n=ma.node_tree.nodes;l=ma.node_tree.links;b=n.get('Principled BSDF')
 if b is None or b.inputs['Emission Strength'].is_linked or b.inputs['Emission Color'].is_linked:continue
 tex=n.new('ShaderNodeTexCoord');tex.label='1256 per lens local coordinates'
 sep=n.new('ShaderNodeSeparateXYZ');l.new(tex.outputs['Generated'],sep.inputs[0])
 ramp=n.new('ShaderNodeValToRGB');ramp.label='1256 inferred vertical diffusion';R=ramp.color_ramp;R.interpolation='EASE'
 R.elements[0].position=0.;R.elements[0].color=(.46,.46,.46,1)
 R.elements[1].position=1.;R.elements[1].color=(.92,.92,.92,1)
 R.elements.new(.58).color=(.54,.54,.54,1)
 l.new(sep.outputs['Z'],ramp.inputs[0])
 mult=n.new('ShaderNodeMath');mult.operation='MULTIPLY';mult.label='1256 source-like diffuse gradient';l.new(ramp.outputs['Color'],mult.inputs[0])
 rows.append((ma,b,mult,tuple(b.inputs['Emission Color'].default_value)))
assert rows,'no compatible lamp material'
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 # Disconnect before previous hooks so base material is still authoritative.
 for ma,b,mult,col in rows:
  for ll in list(b.inputs['Emission Strength'].links):
   if ll.from_node==mult:ma.node_tree.links.remove(ll)
  b.inputs['Emission Color'].default_value=col
 prev(m)
 if m=='dusk' and os.getenv('BUND_LANTERN_DIFFUSER','1')=='1':
  for ma,b,mult,col in rows:
   original=float(b.inputs['Emission Strength'].default_value);mult.inputs[1].default_value=original
   # Real source has strongly yellow lower lens. Preserve red and green
   # dominance, suppress only over-clipped blue, no additional point lights.
   b.inputs['Emission Color'].default_value=(col[0],min(1,col[1]*1.08),col[2]*.68,1)
   ma.node_tree.links.new(mult.outputs[0],b.inputs['Emission Strength'])
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'lantern-diffuser-1256-public.json').write_text(json.dumps({'materials':list(mats),'compatibleMaterialCount':len(rows),'target':'dusk only','verticalEmissionMultiplier':[[0,.46],[.58,.54],[1,.92]],'blueChannelMultiplier':.68,'limits':'Approximate source-observed warm gradient. World point lighting unchanged; actual independent validation required.'},indent=2));print('1256 lens diffuser materials',len(rows),flush=True)

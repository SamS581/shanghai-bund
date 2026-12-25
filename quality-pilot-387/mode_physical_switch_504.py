"""Maintain selected optional material and observed mode switches."""
from pathlib import Path
exec(compile((Path.cwd()/'quality-pilot-387/mode_physical_switch_483.py').read_text(),'prior_modes','exec'))
prior_mode_504=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_504(mode,enable_near,enable_day_ground)
 ma=bpy.data.materials.get('rough Huangpu water')
 if ma:
  q=ma.node_tree.nodes.get('Water physical dusk albedo toggle 499')
  if q:q.inputs[0].default_value=float(mode=='dusk')

# 551: Photo-derived pier detail comes only from dusk training capture.
prior_mode_551=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_551(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.name.startswith('546 observed pier face ') and ma.use_nodes:
   g=ma.node_tree.nodes.get('551 dusk-only observed pier blend')
   if g:g.inputs[1].default_value=float(mode=='dusk')

# 561: survey-specific vendor cart lights, consistent with original mode switch.
prior_mode_561=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_561(mode,enable_near,enable_day_ground)
 for o in bpy.data.objects:
  if o.type=='LIGHT' and o.name.startswith('561 ') and 'vendor display light' in o.name:
   o.data.energy=0 if mode=='day' else (14 if 'blue' in o.name else 11)

# 566 representative cargo vessel: navigation lamps obey scene lighting.
prior_mode_566=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_566(mode,enable_near,enable_day_ground)
 ma=bpy.data.materials.get('566 barge navigation lamp')
 if ma and ma.use_nodes:
  bs=ma.node_tree.nodes.get('Principled BSDF')
  if bs:bs.inputs['Emission Strength'].default_value=0. if mode=='day' else (.65 if mode=='dusk' else 2.)

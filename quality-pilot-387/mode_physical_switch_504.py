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

# 579: selected stationary inferred west-side indirect illumination, night-only.
prior_mode_579=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_579(mode,enable_near,enable_day_ground)
 for o in bpy.data.objects:
  if o.type=='LIGHT' and o.name.startswith('579 inferred urban facade spill'):
   o.data.energy=float(o.get('night_energy_inferred',700.)) if mode=='night' else 0.
   o.hide_render=(mode!='night')

# 580: masked true-photo day-only landmark radiance. No source contribution
# in dusk/night; physically corrected geometry persists in all modes.
prior_mode_580=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_580(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('landmark 580 '):
   q=ma.node_tree.nodes.get('580 day north observed facade toggle')
   if q:q.outputs[0].default_value=float(mode=='day')

# 584: 2025 direct night observations on fixed modeled west landmark surfaces.
prior_mode_584=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_584(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if not ma.use_nodes:continue
  for q in ma.node_tree.nodes:
   if q.name.startswith('584 night north observed facade toggle') or q.name=='584 Bank hip roof night illumination':
    q.outputs[0].default_value=float(mode=='night')

# 590: bounded measured-neighborhood foliage core, actual dusk radiance blend.
prior_mode_590=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_590(mode,enable_near,enable_day_ground)
 ma=bpy.data.materials.get('590 dark evergreen core observed dusk radiance')
 if ma and ma.use_nodes:
  q=ma.node_tree.nodes.get('590 dusk foliage core observed toggle')
  if q:q.outputs[0].default_value=.5 if mode=='dusk' else 0.

# 595: supported actual photo radiance on bounded 3D canopy facets.
prior_mode_595=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_595(mode,enable_near,enable_day_ground)
 ma=bpy.data.materials.get('595 actual masked 3D foliage surface')
 if ma and ma.use_nodes:
  q=ma.node_tree.nodes.get('595 native foliage dusk radiance toggle')
  if q:q.outputs[0].default_value=.80 if mode=='dusk' else 0.

# 603: source-specific registered daylight on existing authored architecture.
prior_mode_603=apply_optional_mode
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 prior_mode_603(mode,enable_near,enable_day_ground)
 for ma in bpy.data.materials:
  if ma.use_nodes and ma.name.startswith('landmark 603 true day architecture'):
   q=ma.node_tree.nodes.get('603 observed day architecture toggle')
   if q:q.outputs[0].default_value=float(mode=='day')

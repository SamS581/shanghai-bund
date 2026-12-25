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

"""Apply optional physically-based day-ground and near west projection
toggles AFTER existing lighting setup, preserving dusk/night other materials."""
import bpy
def apply_optional_mode(mode,enable_near=True,enable_day_ground=True):
 for ma in bpy.data.materials:
  if not ma.use_nodes:continue
  n=ma.node_tree.nodes
  for tag in ('day','dusk'):
   q=n.get('Near west '+tag+' toggle 458')
   if q:q.outputs[0].default_value=float(enable_near and tag==mode)
  q=n.get('Northern observed dusk toggle 463')
  if q:q.outputs[0].default_value=float(mode=='dusk')
  q=n.get('Customs measured lit dial toggle 483')
  if q:q.outputs[0].default_value=float(mode!='day')
  q=n.get('Corrected west landmark dusk toggle 483')
  if q:q.outputs[0].default_value=float(mode=='dusk')
  q=n.get('Northern observed day toggle 472')
  if q:q.outputs[0].default_value=float(mode=='day')
  q=n.get('Southern observed dusk toggle 468')
  if q:q.outputs[0].default_value=float(mode=='dusk')
  q=n.get('Daylight physical material toggle 456')
  if q:
   q.inputs[0].default_value=float(enable_day_ground and mode=='day')
   n['Physical daytime diffuse gain 456'].inputs[1].default_value=ma['physical_day_gain_456']

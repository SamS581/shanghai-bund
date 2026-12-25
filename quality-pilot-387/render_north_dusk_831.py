"""Same actual northwest whole-photo camera and smooth environment,
candidate only transfers true native dusk color on existing measured
bank/roof surfaces. No holdout colors in source selection."""
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';s=(p/'render_smooth_sky_768.py').read_text().replace('route-sky-768-actual','north-dusk-831-actual').replace("['baseline','smooth766']","['base','native830']").replace("variant=='smooth766'","True")
s=s.replace("setup=set_route_sky_766","for ma in bpy.data.materials:\n   if ma.use_nodes:\n    for node in ma.node_tree.nodes:\n     if node.name.startswith('830 dusk native north facade toggle'):node.outputs[0].default_value=float(variant=='native830')\n  setup=set_route_sky_766")
exec(compile(s,'north_dusk_831','exec'))

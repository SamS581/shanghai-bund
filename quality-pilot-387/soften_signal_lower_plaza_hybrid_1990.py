"""Conservative soft transition INSIDE corroborated source support only."""
import bpy
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';m=bpy.data.materials['1990 lower plaza scanned and observed dusk hybrid'];m.node_tree.nodes['Native observed dusk only'].image=bpy.data.images.load(str(O/'lower-plaza-actual-soft-observed-private.png'));m.node_tree.nodes['Dusk photo mix amount'].inputs[1].default_value=.45
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-lower-plaza-hybrid-soft-1990-trial.blend'))

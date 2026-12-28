"""Bounded second intensity trial of the same previously inferred light;
not a calibrated photometric solution. Keep all world and geometry fixed."""
import bpy,json
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;o=s.objects['1693 inferred nearby promenade pool'];d=o.data
assert d.type=='AREA' and abs(d.energy-120)<.01
d.energy=60.
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-night-lower-plaza-pool-low-1994-trial.blend'))

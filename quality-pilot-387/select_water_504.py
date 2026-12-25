"""Apply validated dusk water calibration and save the physical scene."""
import bpy
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
exec(compile((p/'apply_water_albedo_499.py').read_text(),'selected_training_water','exec'))
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-504-water-selected.blend'))

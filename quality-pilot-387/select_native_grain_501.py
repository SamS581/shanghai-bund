"""Apply selected measured-relative granite grain to the validated rail scene."""
import bpy
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
exec(compile((p/'apply_stone_grain_496.py').read_text(),'selected-grain','exec'))
assert len(knobs)==13
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-501-grain-selected.blend'))

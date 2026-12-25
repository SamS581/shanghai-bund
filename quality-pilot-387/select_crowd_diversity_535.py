"""Save new selected physical geometry/crowd version without replacing prior."""
import bpy
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
exec(compile((p/'apply_crowd_diversity_534.py').read_text(),'selected_crowd','exec'))
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-535-diverse-selected.blend'))

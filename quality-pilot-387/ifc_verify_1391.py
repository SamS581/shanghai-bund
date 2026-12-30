"""Reproduce the broad CP959 diagnostic. Supply -- output.png [private-frame.jpg].
Without a frame render the unchanged baseline. With a frame apply both trials.
"""
import runpy
import sys
from pathlib import Path
import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index('--')+1:]
assert len(args) in (1,2) and not Path(args[0]).exists()
root = Path(__file__).parent
scene = runpy.run_path(str(root/'ifc_view_1389.py'))['view']()
for obj in scene.objects:
    if obj.hide_render or obj.type not in ('MESH','CURVE'):
        continue
    box = [obj.matrix_world @ Vector(p) for p in obj.bound_box]
    if (max(p.x for p in box)<90 or min(p.y for p in box)>550
            or max(p.y for p in box)<-500 or max(p.z for p in box)<20):
        obj.hide_render = True
if len(args)==2:
    runpy.run_path(str(root/'ifc_shell_1390.py'))['apply'](args[1])
    runpy.run_path(str(root/'pudong_entry_1391.py'))['correct']()
scene.render.filepath = str(Path(args[0]).resolve())
bpy.ops.render.render(write_still=True)

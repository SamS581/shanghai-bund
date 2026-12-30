"""Run inside the private CP1389 sector with -- /absolute/frame.jpg /existing/output-dir."""
import runpy
import sys
from pathlib import Path
import bpy

root = Path(__file__).parent
frame, output = map(Path, sys.argv[sys.argv.index('--')+1:])
assert frame.is_file() and output.is_dir()
scene = runpy.run_path(str(root/'ifc_view_1389.py'))['view']()
start = scene.camera.location.copy()
for label in ['control','facade']:
    if label == 'facade':
        runpy.run_path(str(root/'ifc_shell_1390.py'))['apply'](str(frame))
    for offset in [0,12]:
        scene.camera.location = start.copy()
        scene.camera.location.y += offset
        path = output / f'{label}-{offset}.png'
        if path.exists():
            raise FileExistsError(path)
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)

"""Run in the private CP1389 sector with -- frame.jpg output-dir green glass, roof, hotel, or curved."""
import runpy
import sys
from pathlib import Path
import bpy
from mathutils import Vector

root = Path(__file__).parent
source, directory, *labels = sys.argv[sys.argv.index('--')+1:]
source = str(Path(source).resolve())
folder = Path(directory).resolve()
assert labels and folder.is_dir()
def script(name):
    return runpy.run_path(str(root/name))

scene = script('ifc_view_1389.py')['view']()
script('ifc_shell_1390.py')['apply'](source)
script('pudong_entry_1391.py')['correct']()
scene.camera.rotation_euler = Vector((1,.045,.134)).to_track_quat('-Z','Y').to_euler()
scene.camera.data.lens = 126
scene.render.resolution_x = 720
start = scene.camera.location.copy()
assert labels in (['green'], ['glass'], ['green','glass'], ['roof'], ['hotel'], ['curved'])
for label in labels:
    if label in ('glass','roof','hotel','curved'):
        script('east_glass_1392.py')['apply'](source)
    if label in ('roof','hotel','curved'):
        script('glass_roof_1393.py')['apply']()
    if label in ('hotel','curved'):
        script('river_hotel_1394.py')['apply'](source)
    if label == 'curved':
        script('curved_glass_1395.py')['apply'](source)
    for offset in (0,12):
        scene.camera.location = start.copy()
        scene.camera.location.y += offset
        path = folder / f'{label}{offset}.png'
        if path.exists():
            raise FileExistsError(path)
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)

"""Compare CP1391 and CP1395 upper skyline on the broader CP959 diagnostic.
Run on a fresh CP959 cache with -- source.jpg new-output-directory.
"""
from pathlib import Path
import sys
import runpy
import bpy
from mathutils import Vector

source, dest = map(lambda x: Path(x).resolve(),sys.argv[sys.argv.index('--')+1:])
dest.mkdir(exist_ok=False)
root = Path(__file__).parent


def stage(name):
    return runpy.run_path(str(root/(name+'.py')))


scene = stage('ifc_view_1389')['view']()
for obj in scene.objects:
    if obj.hide_render or obj.type not in ('MESH','CURVE'):
        continue
    box = [obj.matrix_world @ Vector(p) for p in obj.bound_box]
    if (max(p.x for p in box)<90 or min(p.y for p in box)>550
            or max(p.y for p in box)<-500 or max(p.z for p in box)<20):
        obj.hide_render = True
scene.camera.rotation_euler = Vector((1,.095,.181)).to_track_quat('-Z','Y').to_euler()
scene.camera.data.lens = 79
scene.render.resolution_x = 1000
scene.render.resolution_y = 560
scene.cycles.samples = 10
scene.render.use_persistent_data = True
stage('ifc_shell_1390')['apply'](str(source))
stage('pudong_entry_1391')['correct']()
for label in ['before','after']:
    if label=='after':
        stage('east_glass_1392')['apply'](str(source))
        stage('glass_roof_1393')['apply']()
        stage('river_hotel_1394')['apply'](str(source))
        stage('curved_glass_1395')['apply'](str(source))
    scene.render.filepath = str(dest/(label+'.png'))
    bpy.ops.render.render(write_still=True)

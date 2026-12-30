"""CP959 broader skyline test with private input. Run on a fresh file.
-- /absolute/4236.jpg /absolute/new-directory
"""
from pathlib import Path
import sys
import runpy
import bpy
from mathutils import Vector


def compare(frame,dest):
    root = Path(__file__).parent
    def stage(name):
        return runpy.run_path(str(root/(name+'.py')))
    dest.mkdir(exist_ok=False)
    scene = stage('ifc_view_1389')['view']()
    for obj in scene.objects:
        if obj.hide_render or obj.type not in ('MESH','CURVE'):
            continue
        box = [obj.matrix_world @ Vector(p) for p in obj.bound_box]
        if obj.name == 'solid east context 164957811':
            continue
        if (max(p.x for p in box)<90 or min(p.y for p in box)>550
                or max(p.y for p in box)<-500 or max(p.z for p in box)<20):
            obj.hide_render = True
    scene.camera.rotation_euler = Vector((1,.166,.161)).to_track_quat('-Z','Y').to_euler()
    scene.camera.data.lens = 58
    scene.render.resolution_x = 1184
    scene.render.resolution_y = 640
    scene.cycles.samples = 10
    scene.render.use_persistent_data = True
    stage('ifc_shell_1390')['apply'](str(frame))
    stage('pudong_entry_1391')['correct']()
    stage('east_glass_1392')['apply'](str(frame))
    stage('glass_roof_1393')['apply']()
    stage('river_hotel_1394')['apply'](str(frame))
    stage('curved_glass_1395')['apply'](str(frame))
    for label in ['before','after']:
        if label=='after':
            stage('context_glass_1396')['apply']()
            stage('boc_tower_1397')['apply'](str(frame))
            stage('bocom_pair_1398')['apply']()
            stage('pingan_1399')['apply'](str(frame))
            stage('context_extend_1400')['apply']()
        scene.render.filepath = str(dest/(label+'.png'))
        bpy.ops.render.render(write_still=True)


if __name__ == '__main__':
    compare(*(Path(x).resolve() for x in sys.argv[sys.argv.index('--')+1:]))

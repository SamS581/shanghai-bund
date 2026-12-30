"""Private left sector. Blender ... -P this.py -- frame.jpg output-directory."""
import bpy,runpy,sys
from mathutils import Vector
from pathlib import Path

root = Path(__file__).parent
frame, folder = [Path(p).resolve() for p in sys.argv[sys.argv.index('--')+1:]]
folder.mkdir(exist_ok=False)

def stage(name):
    return runpy.run_path(str(root/(name+'.py')))

s = stage('ifc_view_1389')['view']()
stage('ifc_shell_1390')['apply'](str(frame))
stage('pudong_entry_1391')['correct']()
s.camera.rotation_euler = Vector((1,.266,.132)).to_track_quat('-Z','Y').to_euler()
s.camera.data.lens = 105
s.render.resolution_x = 768
s.render.resolution_y = 480
s.render.use_persistent_data = True
start = s.camera.location.copy()
for label in ['old','bays','tower','pair','dome','finish']:
    if label == 'bays':
        stage('context_glass_1396')['apply']()
    if label == 'tower':
        stage('boc_tower_1397')['apply'](str(frame))
    if label == 'pair':
        stage('bocom_pair_1398')['apply']()
    if label == 'dome':
        stage('pingan_1399')['apply'](str(frame))
    if label == 'finish':
        stage('context_extend_1400')['apply']()
    for delta in (0,12):
        s.camera.location = start.copy()
        s.camera.location.y += delta
        s.render.filepath = str(folder / f'{label}{delta}.png')
        bpy.ops.render.render(write_still=True)

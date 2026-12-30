"""Reopen the private CP1414 copy with auto-execution disabled."""
import bpy
import sys
from pathlib import Path
from mathutils import Vector

s=bpy.context.scene
assert s.get('east_study_revision')==1414
assert s.camera.name=='Promenade start' and s.objects.get('Camera')
assert (s.camera.location-Vector((52.4,-208,-.3237))).length<.001
images=[i for i in bpy.data.images if i.source=='FILE']
assert all(i.packed_file for i in images)
print('packed files',len(images),'objects',len(s.objects),flush=True)
dest=Path(sys.argv[sys.argv.index('--')+1]).resolve()
dest.mkdir(exist_ok=False)
s.render.image_settings.file_format='PNG'
s.cycles.samples=12
s.cycles.use_denoising=False
for side in ('west','east'):
    if side=='west':
        s.camera.rotation_euler=Vector((-1,0,.065)).to_track_quat('-Z','Y').to_euler()
    else:
        s.camera.rotation_euler=Vector((1,.215,.055)).to_track_quat('-Z','Y').to_euler()
    s.render.filepath=str(dest/(side+'.png'))
    bpy.ops.render.render(write_still=True)

"""Verify every camera sample after reopening, then render the opening view."""
from pathlib import Path
import runpy
import sys
import bpy

s=bpy.context.scene
d=runpy.run_path(str(Path(__file__).with_name('walk_eye_1401.py')))
eyes=d['stations'](s)
assert s['east_study_revision']==1424 and s.frame_start==1 and s.frame_end==241
assert all(i.packed_file for i in bpy.data.images if i.source=='FILE')
error=0
for frame in range(1,242):
    s.frame_set(frame)
    k,t=divmod(frame-1,5)
    target=eyes[k].lerp(eyes[min(k+1,48)],t/5)
    error=max(error,(s.camera.matrix_world.translation-target).length)
print('maximum camera error',error,flush=True)
assert error<.0001
s.frame_set(1)
s.cycles.samples=36
out=Path(sys.argv[sys.argv.index('--')+1]).resolve()
d['render'](s,eyes[0],out)

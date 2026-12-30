"""Reopen the private study, check native resources and render the path."""
import runpy
import sys
import bpy
from pathlib import Path

s=bpy.context.scene
dest,n,*stations=sys.argv[sys.argv.index('--')+1:]
out=Path(dest).resolve()
out.mkdir(exist_ok=False)
assert s['east_study_revision'] in (1422,1423)
assert s.camera and s.camera.data.lens==26
assert all(i.packed_file for i in bpy.data.images if i.source=='FILE')
print('verified',s.name,len(s.objects),'images',len(bpy.data.images),flush=True)
d=runpy.run_path(str(Path(__file__).with_name('walk_eye_1401.py')))
eyes=d['stations'](s)
s.cycles.samples=int(n)
s.render.use_persistent_data=True
for i in map(int,stations):
    d['render'](s,eyes[i],out/f'eye{i}.png')

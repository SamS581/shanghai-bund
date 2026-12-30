"""Private CP959 promenade sector for short walking comparisons. Load once
with Blender --disable-autoexec -P this.py -- /absolute/new.blend.
"""
import bpy
import sys
from pathlib import Path
from mathutils import Vector

src = bpy.context.scene
path = Path(sys.argv[sys.argv.index('--')+1])
assert path.is_absolute() and not path.exists()
s = bpy.data.scenes.new('Eastern promenade')
s.camera = src.camera
s.world = src.world
s.collection.objects.link(src.camera)
for o in src.objects:
    if o.type == 'LIGHT' and not o.hide_render and o.data.type == 'SUN':
        s.collection.objects.link(o)
    if o.type not in ('MESH','CURVE'):
        continue
    box = [o.matrix_world @ Vector(v) for v in o.bound_box]
    (x,X),(y,Y),(z,Z) = [(min(a),max(a)) for a in zip(*box)]
    if X-x>300 and z<-3 or any(k in o.name.lower() for k in ('huangpu','water','tide')):
        print('surface',o.name,o.hide_render,round(z,3),round(Z,3),flush=True)
    if o.hide_render:
        continue
    if X<32 or y>720 or Y<-850:
        continue
    if X<250 and (y>-140 or Y<-260):
        continue
    s.collection.objects.link(o)
s.render.engine = 'CYCLES'
for key in ('view_transform','look','exposure','gamma'):
    setattr(s.view_settings,key,getattr(src.view_settings,key))
print('retained',len(s.objects),flush=True)
bpy.data.libraries.write(str(path),{s})

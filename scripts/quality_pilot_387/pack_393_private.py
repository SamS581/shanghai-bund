import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387'
bpy.ops.file.pack_all()
for f in [p/'native-day-gps/day-2-color.png',p/'skyline-anchor/skyline-night-public-expanded-private.png']:
 i=bpy.data.images.load(str(f),check_existing=True);i.pack()
missing=[i.name for i in bpy.data.images if i.source=='FILE' and not i.packed_file];assert not missing,missing
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-393-packed-private.blend'),compress=True)
print('Packed',len(bpy.data.images),'images, all dependencies present',flush=True)

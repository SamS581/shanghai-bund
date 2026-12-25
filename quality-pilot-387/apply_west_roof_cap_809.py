"""Optional physically solid fallback height correction based on training
sky constraints. Exact actual building height remains unknown. Preserve
mapped footprint and material; smooth scaling of generic vertical geometry.
"""
from pathlib import Path
import bpy,json
p=Path.cwd()/'quality-pilot-387';r=json.load(open(p/'west-context-806/height-808-public.json'));o=bpy.data.objects[r['object']]
M=o.matrix_world.copy();I=M.inverted();base=r['previousBaseWorldM'];old=r['previousRoofWorldM'];cap=r['candidateRoofWorldM'];assert base+9<cap<old
ratio=(cap-base)/(old-base)
o.data=o.data.copy()
for v in o.data.vertices:
 x=M@v.co;x.z=base+(x.z-base)*ratio;v.co=I@x
o.data.update()
print('809 physically preserved footprint',o.name,'height scale',ratio,flush=True)

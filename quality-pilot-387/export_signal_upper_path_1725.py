"""Export only current upper-path mesh geometry for anonymous occupancy bounds."""
import bpy,numpy as np,json
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-upper-path-geometry-1725';O.mkdir(exist_ok=True)
o=bpy.data.objects['1656 upper path scoped to fitted landward edge'];m=o.data;m.calc_loop_triangles();V=np.array([o.matrix_world@v.co for v in m.vertices]);V=V[:,[0,2,1]]*[1,1,-1];F=np.array([p.vertices[:]for p in m.loop_triangles],np.int32)
np.savez_compressed(O/'upper-path-triangles.npz',V=V,F=F)
print('UPPER PATH',len(V),len(F),V.min(0).tolist(),V.max(0).tolist())
(O/'upper-path-public.json').write_text(json.dumps({'name':o.name,'vertices':len(V),'triangles':len(F),'bounds':(V.min(0).tolist(),V.max(0).tolist()),'frame':'Local XYZ metres; current represented physical mesh, not surveyed or certified public access.'},indent=2))

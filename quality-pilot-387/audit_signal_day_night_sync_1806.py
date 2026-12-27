"""Read saved dusk/day/night Blender files sequentially, update depsgraph, and verify matching world vertices.
No rendering or scene modification; confirms physical geometry transfer across modes independently of camera images.
"""
import bpy,json,numpy as np,hashlib
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-corrected-shaft-modes-1796';paths={'dusk':J/'signal-middle-plinth-base-fix-1804/signal-dusk-middle-plinth-base-fixed-1804.blend','day':O/'signal-day-corrected-shaft-1796.blend','night':O/'signal-night-corrected-shaft-1796.blend'};main=['1651 Bright source-consistent physical crown','1772 Guangming physical visible podium relief','1788 measured bevelled physical shaft','1791 connected crown and podium cap','1794 measured six-sided crown and architectural spire','1651 retaining edges and inferred non-notch guard']
def mesh_hash(ob):
 v=np.array([tuple(ob.matrix_world@q.co)for q in ob.data.vertices],dtype='<f4');f=np.asarray([k for p in ob.data.polygons for k in p.vertices],dtype='<i4');return {'sha256':hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest(),'vertices':len(v),'faces':len(ob.data.polygons),'worldTranslation':list(ob.matrix_world.translation)}
result={}
for mode,path in paths.items():
 bpy.ops.wm.open_mainfile(filepath=str(path));bpy.context.view_layer.update()
 names=main+[o.name for o in bpy.data.objects if o.name.startswith(('1792 continuous stone parapet','1792 connected graded photographic-pattern stone deck','1792 photographed plinth lamp','1803 intermediate'))]
 record={name:mesh_hash(bpy.data.objects[name])for name in names}
 result[mode]={'worldGeometry':record,'duskPhotoSurfaceObjects':[o.name for o in bpy.data.objects if o.name.startswith(('1788 fixed corroborated shaft appearance','1795 fixed photo crown'))]}
 ref=result['dusk']['worldGeometry'];same={n:(n in ref and v['sha256']==ref[n]['sha256'])for n,v in record.items()};result[mode]['matchToDusk']=same;print(mode,len(record),sum(same.values()),'dusk photo layer count',len(result[mode]['duskPhotoSurfaceObjects']),flush=True)
out={'limits':'Read-only exact world-coordinate mesh and face hash after view-layer update of saved file. Excludes material and lighting equivalence; dusk photo surfaces intentionally not transferred.','modes':result}
(O/'geometry-sync-audit-public.json').write_text(json.dumps(out,indent=2))

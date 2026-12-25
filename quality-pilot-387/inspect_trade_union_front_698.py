"""Inspect mapped old rear footprint and recover packed licensed daytime
facade reference already present in the prior scene."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'trade-union-front-689';m=json.load(open(d/'front-native-692-report-private.json'));C=np.array(m['centerXZ']);a=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)])
def local(v):
 w=np.array([v.x,-v.y])-C;return [float(w@E),float(w@N),v.z]
o=bpy.data.objects['solid building 178405872'];v=np.array([local(o.matrix_world@v.co) for v in o.data.vertices]);print('generic bounds',v.min(0),v.max(0),'vertices',len(v),'faces',len(o.data.polygons),flush=True)
# Unique ground-level horizontal vertices establish old footprint; old mesh
# can be cut behind the measured facade and retained as mapped rear volume.
rows=np.unique(np.round(v[np.abs(v[:,2]-v[:,2].min())<.08,:2],3),axis=0).tolist()
q=bpy.data.images.get('communications-facade.webp');print('image',q.name if q else None, q.size[:] if q else None, bool(q.packed_file) if q else None,flush=True)
if q and q.packed_file:(d/'existing-day-reference-698.webp').write_bytes(q.packed_file.data)
(d/'rear-existing-698-private.json').write_text(json.dumps({'genericBoundsLocalM':[v.min(0).tolist(),v.max(0).tolist()],'baseFootprintLocalM':rows,'verts':len(v),'faces':len(o.data.polygons),'oldImage':q.name if q else None,'oldImageSize':list(q.size) if q else None},indent=2))

"""Read-only source-aligned raised edge and guard audit; find boundary, no deletion."""
import bpy,json,numpy as np
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-south-stone-parapet-1767';d=json.load(open(O/'parapet-segment-fit-public.json'));a=np.array(d['anchorXYZ']);s=d['slopeXperZ'];n=np.array([1.,-s]);n/=np.linalg.norm(n)
out={}
for name in ['1651 retaining edges and inferred non-notch guard','1656 upper path scoped to fitted landward edge']:
 o=bpy.data.objects.get(name);assert o and o.type=='MESH';V=np.array([tuple(o.matrix_world@q.co)for q in o.data.vertices])[:,[0,2,1]];V[:,2]*=-1
 records=[];counts={}
 for f in o.data.polygons:
  p=V[list(f.vertices)];z=p[:,2];signed=(p[:,[0,2]]-a[[0,2]])@n
  if z.max()<562 or z.min()>576 or signed.max()<-1 or signed.min()>10:continue
  m=o.data.materials[f.material_index].name if f.material_index<len(o.data.materials)else 'none';counts[m]=counts.get(m,0)+1
  records.append({'face':f.index,'material':m,'XYZ':p.tolist(),'zMin':float(z.min()),'zMax':float(z.max()),'signedMin':float(signed.min()),'signedMax':float(signed.max())})
 out[name]={'faceCounts':counts,'faces':records};print(name,counts)
(O/'raised-edge-faces-private.json').write_text(json.dumps(out))

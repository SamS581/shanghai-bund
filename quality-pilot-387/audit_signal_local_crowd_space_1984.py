"""Find ground-supported, non-obstructed local walkway samples to support
anonymous, optional population placement, not identity reconstruction."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'][:,[0,2]]
origin=np.array([185.,500.]);t=np.array([.5707710618,.8211092467]);n=np.array([-.8211092467,.5707710618]);yy=(D-origin)@t;ac=(D-origin)@n;order=np.argsort(yy);yy=yy[order];ac=ac[order]
records=[];names={}
for q in np.arange(40,91,1.5):
 mid=np.interp(q,yy,ac)
 for off in np.arange(-12,14,.7):
  P=origin+q*t+(mid+off)*n;v=Vector((P[0],-P[1],12));hit,loc,no,ix,o,ma=s.ray_cast(deps,v,Vector((0,0,-1)),distance=25)
  if not hit or no.z<.8:continue
  m=None
  try:
   ob=o.evaluated_get(deps);mi=ob.data.polygons[ix].material_index;m=ob.data.materials[mi].name
  except Exception:pass
  if o.name not in names:names[o.name]={'total':0,'mats':{}}
  n0=names[o.name];n0['total']+=1;n0['mats'][m]=n0['mats'].get(m,0)+1
  records.append({'q':float(q),'offset':float(off),'worldXZ':P.tolist(),'groundM':float(loc.z),'object':o.name,'material':m})
print('FLOOR AUDIT',names,flush=True)
(O/'local-crowd-space-private.json').write_text(json.dumps(records,indent=2));(O/'local-crowd-space-public.json').write_text(json.dumps({'limits':'Downward actual scene rays at bounded upper/lower plaza grid, not certified navigation mesh. Not yet deciding new visitor positions.','samples':len(records),'surfaces':names},indent=2))

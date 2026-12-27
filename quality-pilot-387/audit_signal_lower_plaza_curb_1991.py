"""Compare inferred source curb line with current material transition.
No geometry changes; measured model-ground material ray samples only."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';f=np.load(O/'lower-plaza-curb-fit-private.npz');p=f['ends'];axis=f['axis'];normal=f['normal'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
def w(a):return Vector((a[0],-a[2],a[1]))
obs=[];samples=[]
for t in np.linspace(0,1,17):
 center=p[0]*(1-t)+p[1]*t;line=[]
 for d in np.arange(-4,4.01,.2):
  a=center+normal*d;hit,l,n,ix,o,ma=s.ray_cast(deps,w([a[0],-2.0,a[2]]),Vector((0,0,-1)),distance=9);kind=0
  if hit and n.z>.75:
   ob=o.evaluated_get(deps);m=ob.data.materials[ob.data.polygons[ix].material_index].name
   if any(v in m for v in ['inferred local pale plaza backing','source-informed pale plaza apron','lower stone and city land']):kind=1
   if any(v in m for v in ['mapped carriageway micro-asphalt','physically worn white road marking']):kind=2
   samples.append([t,d,kind,float(l.z)])
  else:samples.append([t,d,kind,None])
  line.append((d,kind))
 trans=[.5*(a[0]+b[0])for a,b in zip(line[:-1],line[1:])if set([a[1],b[1]])=={1,2}]
 if trans:obs.append(min(trans,key=abs))
np.savez_compressed(O/'lower-plaza-curb-model-audit-private.npz',samples=np.array([[t,d,k,h if h is not None else np.nan]for t,d,k,h in samples]),offsets=np.array(obs))
r={'limits':'Compared inferred training line to existing model material border; not surveyed physical curb. No geometry changed.','crossSections':17,'unoccludedDirectMaterialTransitions':len(obs),'medianSignedOffsetM':float(np.median(obs)) if obs else None,'medianAbsOffsetM':float(np.median(np.abs(obs))) if obs else None}
(O/'lower-plaza-curb-model-audit-public.json').write_text(json.dumps(r,indent=2));print(r,flush=True)

"""Audit actual standing support and anonymous existing visitor roots in q/across local
north promenade, no scene change, no personal identity. Data for source-density layout."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-crowd-1953';O.mkdir(exist_ok=True)
s=bpy.context.scene;ob=bpy.data.objects['1656 upper path scoped to fitted landward edge'];iv=ob.matrix_world.inverted();deps=bpy.context.evaluated_depsgraph_get()
origin=np.array([185.,500.]);t=np.array([.5707710618,.8211092467]);n=np.array([-.8211092467,.5707710618])
def world(q,d):return origin+q*t+d*n
def root(q,d):
 x,z=world(q,d);return Vector((x,-z,15.))
samples=[]
for q in np.arange(-51.,33.,2.):
 for d in np.arange(-15.,7.01,.5):
  p=root(q,d);ok,k,no,ix=ob.ray_cast(iv@p,iv.to_3x3()@Vector((0,0,-1)),distance=30)
  if not ok:continue
  y=(ob.matrix_world@k).z;hit,loc,norm,idx,top,_=s.ray_cast(deps,p,Vector((0,0,-1)),distance=30.)
  # Ignore standing crowd for availability audit; block all solid overhead/steps/fixtures.
  topName=top.name if hit and top else None
  direct=bool(hit and top and (top.original==ob.original or abs(loc.z-y)<.04))
  samples.append([float(q),float(d),float(y),topName,direct])
actors=[]
for a in s.objects:
 if a.hide_render or any(col.hide_render for col in a.users_collection):continue
 if not any(v in a.name.lower() for v in ['visitor','person','pedestrian']):continue
 if a.type not in ('MESH','EMPTY'):continue
 X=np.array([a.matrix_world.translation.x,-a.matrix_world.translation.y]);q=(X-origin)@t;d=(X-origin)@n
 if -70<q<45 and -20<d<12:actors.append({'name':a.name,'q':float(q),'across':float(d),'worldXZ':X.tolist(),'type':a.type,'instance':a.instance_collection.name if a.instance_collection else None,'z':float(a.matrix_world.translation.z)})
# Report in stations of 10m and actual contiguous direct path ranges.
interval=[]
for q in sorted(set(x[0] for x in samples)):
 vals=[x[1] for x in samples if x[0]==q and x[4]]
 if vals:interval.append({'q':q,'minAcross':min(vals),'maxAcross':max(vals),'directGridCount':len(vals)})
r={'limits':'Actual raised walkway ray audit and top-surface checks; excludes visible obstructions on tested grid, not a certified navmesh. Actor origins approximate and may include duplicate meshes; no person identity.','samples':samples,'pathIntervals':interval,'existingActors':actors}
(O/'north-crowd-space-public.json').write_text(json.dumps(r,indent=2));print('direct grid',sum(x[4] for x in samples),'existing roots',len(actors),'q range',[interval[0],interval[-1]])

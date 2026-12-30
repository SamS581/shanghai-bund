"""Inspect exact native source seat-wall materials and first-hit geometry.
Bounded cache-only; no changes or render."""
import bpy,json,numpy as np,collections
from pathlib import Path
from mathutils import Vector
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;assert 'integrated-static-cache' in bpy.data.filepath
D=json.load((P/'nearfield-seat-wall-frozen-fit-private.json').open());q=np.array(D['lineOrigin']);u=np.array(D['lineDirection']);lo,hi=D['supportRange'];h=D['height'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
def visnames(c,ok=True):
 ok=ok and not c.hide_render;r={o.name for o in c.objects if ok}
 for child in c.children:r.update(visnames(child,ok))
 return r
vis=visnames(s.collection);dep=bpy.context.evaluated_depsgraph_get()
def first(O,ray,dist=45):
 O=Vector(O);d=Vector(ray).normalized();remain=dist
 for _ in range(25):
  hit,loc,n,ix,o,M=s.ray_cast(dep,O,d,distance=remain)
  if not hit:return None
  if not o.hide_render and o.name in vis:
   mat=None
   if o.type=='MESH' and ix<len(o.data.polygons):
    i=o.data.polygons[ix].material_index
    if i<len(o.data.materials)and o.data.materials[i]:mat=o.data.materials[i].name
   return dict(name=o.name,material=mat,point=list(loc),normal=list(n),polygon=int(ix))
  delta=(loc-O).length+.02;O=loc+d*.02;remain-=delta
  if remain<=0:return None
 return None
near=[]
for o in s.objects:
 if o.type!='MESH' or o.hide_render or o.name not in vis:continue
 name=o.name.lower()
 if not any(k in name for k in ('seat','bench','planter','planting','border','west','retaining')):continue
 corners=np.array([o.matrix_world@Vector(v)for v in o.bound_box]);c=corners.mean(0)
 # Mesh may span hundreds of metres; AABB near wall region intersection.
 end=np.array([q+lo*u,q+hi*u]);a=end.min(0)-np.array([5,5,3]);b=end.max(0)+np.array([5,5,5]);mi=corners.min(0);ma=corners.max(0)
 if np.any(ma<a)or np.any(mi>b):continue
 near.append(dict(name=o.name,mesh=o.data.name,vertices=len(o.data.vertices),faces=len(o.data.polygons),materials=[m.name if m else None for m in o.data.materials],bounds=[mi.tolist(),ma.tolist()]))
# Source exposed face probes just between manually traced top/base line.
M=json.load((P/'nearfield-seat-wall-train-marks-private.json').open());C={c['row']:c for c in json.load((P/'nearfield-heritage-train-cameras-private.json').open())};source=[]
for k,marks in M['rows'].items():
 c=C[int(k)];O=B@np.array(c['cameraLocalM']);A=np.array(c['nativeFrame'])
 for a,b in zip(marks['top'],marks['base']):
  xy=(np.array(a)+np.array(b))*0.5;ray=np.array([(xy[0]-c['principal'][0])/c['focal'],(xy[1]-c['principal'][1])/c['focal'],1.])@A
  hit=first(O,ray)
  source.append(dict(row=k,pixel=xy.tolist(),hit=hit))
# Representative exact physical walk-eye ray probes across border line from q along normal.
V=np.array(json.load((R/'original-corridor-third-refined-deck-private.json').open())['vertices']).reshape(-1,31,3);p=V[160,15];O=p+np.array([0,0,1.65]);walking=[]
for k in np.linspace(lo,hi,25):
 for z in [.12,.25,.4,.48]:
  target=q+k*u+np.array([0,0,z]);hit=first(O,target-O)
  walking.append(dict(s=float(k),height=z,hit=hit))
out=dict(nearCandidates=near,trainingFaceRays=source,walkingProbes=walking,trainingHits=dict(collections.Counter(x['hit']['name'] if x['hit'] else 'miss'for x in source)),walkingHits=dict(collections.Counter(x['hit']['name'] if x['hit'] else 'miss'for x in walking)),limits='Cache-only current native geometry/material and rendered-visible first hits. Frozen source straight wall diagnostic is not selected or inserted. No scene changes, no actual render.')
(P/'nearfield-seat-wall-native-inspection-private.json').write_text(json.dumps(out,indent=2));print('near',len(near),'training',out['trainingHits'],'walking',out['walkingHits'],flush=True)

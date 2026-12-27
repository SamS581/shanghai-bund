"""Actual selected physical scene audit beneath measured near/far guard loop.
Determine which existing structural/pavement meshes make up the platform
before replacing a contiguous cell. No final source appearance used."""
import bpy,json,numpy as np,collections
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';D=np.load(O/'stairwell-platform-edge-plane-private.npz');c=D['origin'];a=D['along'];n=D['normal'];q=D['fit'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
def w(p):return Vector((p[0],-p[2],p[1]))
def uw(v):return np.array([v.x,v.z,-v.y])
rec=[];cnt=collections.Counter();floors=[]
for u in np.arange(-4.0,5.1,.35):
 for v in np.arange(-.4,4.75,.30):
  p=c+u*a+v*n;p[1]=3.5;target=float(q[0]*u+q[1]*v+q[2]);hits=[]
  for _ in range(4):
   hit,loc,normal,idx,obj,mat=s.ray_cast(deps,w(p),Vector((0,0,-1)),distance=15)
   if not hit:break
   z=float(loc.z);name=obj.name;material=None
   if obj.type=='MESH' and 0<=idx<len(obj.data.polygons):
    k=obj.data.polygons[idx].material_index
    if k<len(obj.data.materials)and obj.data.materials[k]:material=obj.data.materials[k].name
   hits.append({'obj':name,'z':z,'normalZ':float(normal.z),'material':material})
   if normal.z>.7 and z<target+.75 and z>target-1:
    cnt[(name,material)]+=1;floors.append([float(u),float(v),z,target]);break
   p=uw(loc);p[1]-=.04
  rec.append({'u':float(u),'v':float(v),'expectedGround':target,'hits':hits})
G=np.array(floors);print('PLATFORM FLOOR GROUPS',cnt,'n',len(G),'z residual',np.quantile(G[:,2]-G[:,3],[0,.1,.5,.9,1]).tolist()if len(G)else None,flush=True)
objects=[]
for name,material in cnt:
 if name in [o['name']for o in objects]:continue
 ob=bpy.data.objects.get(name)
 if not ob or ob.type!='MESH':continue
 P=np.array([ob.matrix_world@v.co for v in ob.data.vertices]);P=P[:,[0,2,1]];P[:,2]*=-1
 ids=[];mats=[];faces=[];used=set()
 for face in ob.data.polygons:
  ix=np.array(face.vertices);p=P[ix].mean(0);u=(p-c)@a;v=(p-c)@n
  if -6<u<7 and -2<v<6 and -7<p[1]<1.5:
   faces.append(ix.tolist());mats.append(face.material_index);used.update(ix.tolist());ids.append(face.index)
 objects.append({'name':name,'localPolygons':len(faces),'materials':[m.name if m else None for m in ob.data.materials]})
 safe=''.join(x for x in name if x.isalnum()or x in '-_')[:100]
 (O/f'platform-mesh-{safe}-private.json').write_text(json.dumps({'name':name,'positions':{str(i):P[i].tolist()for i in used},'faces':faces,'materialIndices':mats,'polygonIndices':ids},separators=(',',':')))
(O/'stairwell-platform-scene-audit-private.json').write_text(json.dumps(rec))
rep={'floorSamples':len(G),'floorGroups':[{'object':k[0],'material':k[1],'count':v}for k,v in cnt.items()],'actualMinusInferredGroundQuantilesM':np.quantile(G[:,2]-G[:,3],[0,.1,.5,.9,1]).tolist()if len(G)else None,'objects':objects,'limits':'Actual selected scene world ray audit on the small measured platform. Inferred target from guard/curb support; projected scene floor has not been validated.'}
(O/'stairwell-platform-scene-audit-public.json').write_text(json.dumps(rep,indent=2))

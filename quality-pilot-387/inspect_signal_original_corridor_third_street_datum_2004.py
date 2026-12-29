"""Audit existing terrain and street mesh grades behind the west promenade.
Do not alter source geometry. Export candidate object locations and visible
ground from the same world coordinates as the calibrated source."""
import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();T=bpy.data.objects.get('1656 continuous graded mapped terrain')
assert T and T.type=='MESH'
V=np.array([list(T.matrix_world@v.co)for v in T.data.vertices]);records=[];objs=[]
for o in s.objects:
 if o.type!='MESH' or not any(k in o.name.lower()for k in ('road','street','terrain','ground','asphalt','sidewalk')):continue
 b=np.array([list(o.matrix_world@Vector(v))for v in o.bound_box]);lo=b.min(0);hi=b.max(0)
 if hi[0]<-70 or lo[0]>12 or hi[1]<-90 or lo[1]>-15:continue
 objs.append(dict(name=o.name,meshVertices=len(o.data.vertices),bounds=[lo.tolist(),hi.tolist()],hiddenRender=o.hide_render))
for y in (-80,-65,-55,-45,-30):
 for x in (12,5,0,-6,-12,-20,-30,-40,-50,-60):
  a=Vector((x,y,25));hits=[]
  for j in range(18):
   hit,p,n,ix,o,m=s.ray_cast(dep,a,Vector((0,0,-1)),distance=50)
   if not hit:break
   hits.append(dict(name=o.name,z=float(p.z),normalZ=float(n.z)))
   if o.name==T.name:break
   a=p+Vector((0,0,-.015))
  records.append(dict(x=x,y=y,hits=hits))
np.savez_compressed(R/'original-corridor-third-street-existing-terrain-private.npz',world=V)
D=dict(terrain= T.name,vertices=len(V),faces=len(T.data.polygons),bounds=[V.min(0).tolist(),V.max(0).tolist()],roadObjects=objs,verticalProfiles=records)
(R/'original-corridor-third-street-datum-audit-private.json').write_text(json.dumps(D,indent=2));print('terrain',len(V),len(T.data.polygons),'nearby street/ground meshes',len(objs))
for j in records:
 if j['y']==-55: print(j['x'],[(p['name'],round(p['z'],2))for p in j['hits'][:4]])

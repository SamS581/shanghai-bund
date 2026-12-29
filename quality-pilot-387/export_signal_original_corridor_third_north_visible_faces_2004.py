"""Export only physically visible mapped planar quad facade faces, from
scene rays in training source-defined architectural regions. Temporary
scene; no geometry change or write to the selected .blend."""
import bpy,json,numpy as np,collections
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';D=json.load(open(R/'original-corridor-third-north-visible-rays-private.json'));s=bpy.context.scene;bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();counts=collections.defaultdict(collections.Counter);faces={}
for q in D:
 o=Vector(q['origin'])
 for ray in q['directions']:
  hit,p,n,ix,ob,M=s.ray_cast(dep,o,Vector(ray),distance=2300.)
  if hit and ob.name=='solid north context 442978949':continue
  if not hit or ob.type!='MESH' or ix<0 or ix>=len(ob.data.polygons) or abs(n.z)>.3 or (p-o).length<50:continue
  if any(k in ob.name.lower() for k in ('tree','foliage','canopy','visitor','lamp','rail','paving','roof','boat','vessel','water','poster','kiosk','cloth')):continue
  po=ob.data.polygons[ix]
  if len(po.vertices)!=4:continue
  vv=np.array([list(ob.matrix_world@ob.data.vertices[i].co)for i in po.vertices]);normal=np.cross(vv[1]-vv[0],vv[3]-vv[0]);area=np.linalg.norm(normal)
  if area<45 or abs(normal[2])/area>.20 or abs((p-Vector(vv[0]))@Vector(normal/area))>.2:continue
  key=(ob.name,ix);counts[key][q['row']]+=1
  mat=ob.data.materials[po.material_index];faces[key]=dict(object=ob.name,face=int(ix),vertices=vv.tolist(),material=mat.name if mat else None,areaM2=float(area))
out=[]
for k,c in sorted(counts.items(),key=lambda z:sum(z[1].values()),reverse=True):
 if sum(c.values())<8 or len(c)<3:continue
 o=faces[k];o.update(trainingHits=sum(c.values()),trainingViews=len(c),byTrainingRow=dict(c));out.append(o)
(R/'original-corridor-third-north-visible-faces-private.json').write_text(json.dumps(out,indent=2));print('qualified visible faces',len(out),[(x['object'],x['face'],x['trainingHits'])for x in out[:20]])

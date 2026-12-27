"""Locate actual selected scene geometry corresponding to source-observed construction cover and roof."""
import bpy,numpy as np,json
from mathutils import Vector
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-adjacent-heritage-source-1860';O=J/'signal-adjacent-heritage-audit-1864';O.mkdir(exist_ok=True);cams={q['row']:q for q in json.load(open(A/'heritage-cameras-public.json'))['views']};s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();bpy.context.view_layer.update()
def w(v):return Vector((v[0],-v[2],v[1]))
def xyz(v):return [v[0],v[2],-v[1]]
def ray(q,p):
 C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=f+(p[0]-(q['W']-1)/2)*r/q['F']-(p[1]-(q['H']-1)/2)*u/q['F'];return C,v/np.linalg.norm(v)
points={59:[(532,337),(512,365),(330,399),(306,460),(423,351),(828,389),(823,445),(875,510)],63:[(522,330),(500,380),(265,386),(274,446),(371,334),(781,402),(775,466)],67:[(510,334),(493,373),(275,368),(278,425),(347,324),(699,412),(695,448)],73:[(514,345),(490,371),(340,372),(358,410),(369,327),(638,409)]}
rows=[];objects=set()
for row,ps in points.items():
 for p in ps:
  C,D=ray(cams[row],p);ok,loc,n,ix,ob,mat=s.ray_cast(dg,w(C),w(D),distance=800)
  if ok:rows.append({'row':row,'sourcePixel':p,'object':ob.name,'face':ix,'worldXYZ':xyz(loc)});objects.add(ob.name)
for ob in s.objects:
 if ob.type=='MESH' and any(k in ob.name.lower()for k in ['heritage','dome','gable','physical coherent near-context','context facade']):
  v=np.array([xyz(ob.matrix_world@Vector(x))for x in ob.bound_box]);lo,hi=v.min(0),v.max(0)
  if lo[0]<160 and hi[0]>105 and lo[2]<580 and hi[2]>525:objects.add(ob.name)
items=[]
for n in sorted(objects):
 ob=bpy.data.objects.get(n)
 if ob.type!='MESH' or any(k in n.lower()for k in ('tree','foliage','leaf','visitor','plant','shrubs')):continue
 V=np.asarray([xyz(ob.matrix_world@v.co)for v in ob.data.vertices]);used=np.unique([i for p in ob.data.polygons for i in p.vertices]);lo,hi=V[used].min(0),V[used].max(0);materials=[m.name for m in ob.data.materials if m]
 f=[];sampleIds={q['face']for q in rows if q['object']==n}
 for p in ob.data.polygons:
  v=V[list(p.vertices)];cen=v.mean(0)
  if p.index in sampleIds or (105<cen[0]<160 and 525<cen[2]<580 and cen[1]<50):
   f.append({'index':p.index,'materialIndex':p.material_index,'vertexIndices':list(p.vertices),'XYZ':v.tolist()})
 items.append({'name':n,'usedBoundsXYZ':[lo.tolist(),hi.tolist()],'faces':len(ob.data.polygons),'hidden':ob.hide_render,'materialNames':materials,'localFaces':f})
(O/'heritage-object-audit-private.json').write_text(json.dumps({'rayHits':rows,'objects':items},indent=2))
print('HITS',json.dumps(rows,indent=2));print('OBJECTS',[(v['name'],v['faces'],len(v['localFaces']),v['usedBoundsXYZ'])for v in items])

"""Find current physical shoreline visual context and compare with independently projected source landmarks."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-forward-context-audit-1872';O.mkdir(exist_ok=True)
s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();bpy.context.view_layer.update()
def w(p):return Vector((p[0],-p[2],p[1]))
def xyz(v):return [float(v[0]),float(v[2]),float(-v[1])]
rows=[]
terms=('shore','seawall','water','rail','pier','boat','ship','vessel','promenade','deck','tree','stair','landing','road','context','bank','surface','fence','mast','lamp')
for ob in s.objects:
 if ob.type!='MESH' or ob.hide_render or not any(t in ob.name.lower()for t in terms):continue
 v=np.array([xyz(ob.matrix_world@Vector(i))for i in ob.bound_box]);lo,hi=v.min(0),v.max(0)
 if hi[0]<220 or lo[0]>600 or hi[2]<550 or lo[2]>1200:continue
 rows.append({'name':ob.name,'bboxMinXYZ':lo.tolist(),'bboxMaxXYZ':hi.tolist(),'faces':len(ob.data.polygons),'mats':[m.name if m else None for m in ob.data.materials]})
cams={q['row']:q for q in json.load(open(J/'signal-forward-source-1868/forward-cameras-public.json'))['views']}
def ray(q,p):
 C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=f+(p[0]-(q['W']-1)/2)*r/q['F']-(p[1]-(q['H']-1)/2)*u/q['F'];return C,v/np.linalg.norm(v)
marks={75:[(132,540),(249,530),(171,500),(175,602),(300,570),(690,480),(700,520),(560,493)],79:[(33,560),(195,545),(208,501),(206,614),(350,513),(789,478),(745,553),(600,512)],83:[(90,555),(260,510),(420,550),(606,576),(842,522)],86:[(150,545),(390,510),(580,600),(670,523)]}
hits=[]
for i,ps in marks.items():
 for p in ps:
  C,d=ray(cams[i],p);ok,loc,n,ix,ob,mat=s.ray_cast(dg,w(C),w(d),distance=2800)
  hits.append({'row':i,'pixel':p,'object':ob.name if ok else None,'XYZ':xyz(loc)if ok else None})
(O/'forward-context-audit-public.json').write_text(json.dumps({'limits':'Existing modeled objects and rays, not measured shoreline. Source camera heights retained.','objects':rows,'hits':hits},indent=2));print('objects',len(rows));print(json.dumps(hits,indent=2))

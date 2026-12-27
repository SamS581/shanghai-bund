"""Training-only ray audit of the actual existing facade against the strongest hotel plane.
No geometry change, no source holdout fitting. Distinguish old shell, cladding and photo panels.
"""
import bpy,numpy as np,json,collections
from mathutils import Vector
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-hotel-facade-atlas-1919';R=json.load(open(O/'hotel-atlas-public.json'))
A=J/'signal-forward-source-1868';cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']}
P=np.array(R['centreXZ']);t=np.array(R['alongXZ']);n=np.array(R['facingXZ']);u0,u1,y0,y1=R['uvBounds'];s=bpy.context.scene;bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
def w(p):return Vector((p[0],-p[2],p[1]))
def xyz(v):return np.array([v.x,v.z,-v.y])
def at(u,y):
 v=P+t*u;return np.array([v[0],y,v[1]])
def project(i,X):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);d=X-C;z=d@f;return (q['W']-1)/2+q['F']*(d@r)/z,(q['H']-1)/2-q['F']*(d@u)/z,z
rows=[]
for i in [60,63,65,67,71,73]:
 C=np.array(cams[i]['C'])
 for u in np.linspace(u0+1,u1-1,10):
  for y in np.linspace(y0+1,y1-1,10):
   X=at(u,y);x,py,z=project(i,X)
   if z<25 or not(850<x<1095 and 4<py<300):continue
   Cw=w(C);d=w(X)-Cw;ok,hit,no,face,ob,m=s.ray_cast(dg,Cw,d.normalized(),distance=d.length+20)
   if not ok:continue
   p=xyz(hit);sd=float((p[[0,2]]-P)@n);mi=ob.data.polygons[face].material_index if ob.type=='MESH' and 0<=face<len(ob.data.polygons)else -1
   material=ob.data.materials[mi].name if ob.type=='MESH' and 0<=mi<len(ob.data.materials)and ob.data.materials[mi]else None
   rows.append({'row':i,'u':float(u),'y':float(y),'offsetM':sd,'object':ob.name,'material':material,'face':face})
by={}
for name,count in collections.Counter(q['object']for q in rows).items():
 x=np.asarray([q['offsetM']for q in rows if q['object']==name]);by[name]={'count':count,'offsetMMedian':float(np.median(x)),'offsetRangeM':np.percentile(x,[10,90]).tolist(),'materials':dict(collections.Counter(str(q['material'])for q in rows if q['object']==name))}
(O/'existing-hotel-ray-audit-public.json').write_text(json.dumps({'limits':'Actual first ray hits of source-constrained plane grid from training camera positions, no holdout and no scene modification. Plane may span more than one facade facet.','samples':len(rows),'hitsByObject':by,'rows':rows},indent=2));print(json.dumps(by,indent=2))

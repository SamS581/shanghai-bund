"""Read-only measured-line guard receiver audit. Never remove any existing
mesh until support, neighboring guard and source-constrained joins are verified."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
W=lambda p:np.array([p[0],-p[2],p[1]],np.float64)
fit=json.loads((R/'cd-straight-guard-supported-line-fit-private.json').read_text())
a,b=[W(q) for q in fit['approxAttachmentPoints']];d=b-a;d[2]=0;L=np.linalg.norm(d);d/=L
out=np.array([d[1],-d[0],0.]);out*=np.sign(out[0])
s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
old=bpy.data.objects['1651 retaining edges and inferred non-notch guard'];m=old.data
v=np.array([tuple(old.matrix_world@q.co) for q in m.vertices]);parent=list(range(len(v)))
def find(i):
 while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
 return i
def union(i,j):
 i,j=find(i),find(j)
 if i!=j:parent[max(i,j)]=min(i,j)
for f in m.polygons:
 for i in f.vertices[1:]:union(f.vertices[0],i)
comps={}
for f in m.polygons:comps.setdefault(find(f.vertices[0]),[]).append(f.index)
rows=[]
for root,faces in comps.items():
 ii=np.unique([i for k in faces for i in m.polygons[k].vertices]);pts=v[ii];q=pts-a;t=q@d;lat=q@out
 if t.max()< -1 or t.min()>L+1 or lat.min()>4 or lat.max()< -3:continue
 names={}
 for k in faces:
  n=m.materials[m.polygons[k].material_index].name;names[n]=names.get(n,0)+1
 rows.append(dict(root=root,faces=faces,materials=names,boundsMin=pts.min(0).tolist(),boundsMax=pts.max(0).tolist(),along=[float(t.min()),float(t.max())],lateral=[float(lat.min()),float(lat.max())]))
def hits(p):
 start=Vector((p[0],p[1],p[2]+2));rs=[]
 for _ in range(25):
  ok,l,n,i,o,mat=s.ray_cast(deps,start,Vector((0,0,-1)),distance=12)
  if not ok:break
  rs.append(dict(object=o.name,height=float(l.z),upNormal=float(n.z)))
  start=l+Vector((0,0,-.015))
 return rs
rays=[]
for t in np.linspace(0,1,25):
 p=a+t*(b-a)
 for h in [-.8,-.4,-.2,0,.2,.4,.8]:
  rays.append(dict(t=float(t),offset=h,point=(p+out*h).tolist(),hits=hits(p+out*h)))
piers=[]
for o in s.objects:
 if o.type=='MESH' and ('1743 C grounded pier' in o.name or '1743 D grounded pier' in o.name):
  p=np.array([tuple(o.matrix_world@Vector(q))for q in o.bound_box]);piers.append(dict(name=o.name,min=p.min(0).tolist(),max=p.max(0).tolist()))
report=dict(lineLength=float(L),components=rows,rays=rays,piers=piers)
(R/'cd-straight-guard-connected-receiver-private.json').write_text(json.dumps(report,indent=2))
for x in rows:
 if any('iron rail' in z or 'cable rail' in z for z in x['materials']):print('GUARD',x['root'],len(x['faces']),np.round(x['along'],2),np.round(x['lateral'],2),x['materials'])
for h in [-.8,-.4,-.2,0,.2,.4,.8]:
 rs=[r for r in rays if r['offset']==h]
 n=sum(any(z['upNormal']>.65 and ('upper path' in z['object'].lower() or 'upper deck' in z['object'].lower() or 'promenade' in z['object'].lower()) and .5<r['point'][2]-z['height']<1.6 for z in r['hits']) for r in rs);print('DECK',h,n,'/',len(rs))
print('PIERS',len(piers),'COMPONENTS',len(rows),'RAYS',len(rays),flush=True)

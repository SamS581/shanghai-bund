"""Audit physically visible hotel shell, excluding viewport-only / render-hidden proxies.
Training rays only. Geometry, offset and topology measurements; no modifications.
"""
import bpy, numpy as np, json, collections
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-hotel-renderable-shell-1928';O.mkdir(exist_ok=True)
R=json.load(open(J/'signal-hotel-window-relief-1923/hotel-relief-plan-public.json'))
P=np.asarray(R['wallCentreXZ']);t=np.asarray(R['alongXZ']);n=np.asarray(R['facingXZ']);u0,u1=R['localPanelBoundsU'];y0,y1=R['localPanelBoundsY']
def w(q):return Vector((q[0],-q[2],q[1]))
def xyz(q):return np.array([q.x,q.z,-q.y])
def uv(v):
 p=xyz(v);return [float((p[[0,2]]-P)@t),float(p[1]),float((p[[0,2]]-P)@n)]
def at(u,y,d=0):
 p=P+u*t+d*n;return w([p[0],y,p[1]])
def in_render(o):
 return not o.hide_render and any(not c.hide_render for c in o.users_collection)
s=bpy.context.scene;bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
objs=[o for o in s.objects if o.type=='MESH' and (o.name.startswith('1759 ')or o.name.startswith('1760 '))]
assert objs
rep={'limits':'Render-hidden proxy surfaces excluded; local mesh ray casts from physical source-plane normal, not heldout appearance. A panel must connect to the actual render-visible structure, not overlap old hidden panels.', 'objects':[],'grids':[]}
trees={}
for o in objs:
 e=o.evaluated_get(dg);m=e.to_mesh()
 vs=[o.matrix_world@v.co for v in m.vertices];fs=[tuple(p.vertices)for p in m.polygons];V=np.asarray([uv(v)for v in vs])
 if not len(V):continue
 visible=in_render(o)
 info={'name':o.name,'renderVisible':visible,'vertices':len(V),'faces':len(fs),'localUVDepthBounds':[V.min(0).tolist(),V.max(0).tolist()],'materials':[m.name for m in o.data.materials if m]}
 if visible:trees[o.name]=(BVHTree.FromPolygons(vs,fs,all_triangles=False),V,fs)
 rep['objects'].append(info);e.to_mesh_clear()
for u in np.linspace(u0,u1,17):
 for y in np.linspace(y0,y1,18):
  a=at(u,y,5);d=at(u,y,-5)-a;H=[]
  for name,(tree,V,fs)in trees.items():
   q,no,idx,dist=tree.ray_cast(a,d.normalized(),20)
   if q is not None:H.append((float(dist),name,uv(q)[2],int(idx),float(abs(no.dot(d.normalized())))))
  H.sort()
  rep['grids'].append({'u':float(u),'y':float(y),'hit':H[0]if H else None})
for name,(tree,V,fs)in trees.items():
 mask=(V[:,0]>=u0-3)&(V[:,0]<=u1+3)&(V[:,1]>=y0-4)&(V[:,1]<=y1+4)&(V[:,2]>-5)&(V[:,2]<3)
 q=V[mask];print(name, 'visible local vertices',len(q), 'depth quantiles',np.percentile(q[:,2],[0,10,50,90,100]).tolist()if len(q)else None)
rep['visibleHits']=sum(q['hit'] is not None for q in rep['grids']);rep['visibleHitObjects']=dict(collections.Counter(q['hit'][1]for q in rep['grids'] if q['hit'] is not None))
(O/'renderable-hotel-shell-public.json').write_text(json.dumps(rep,indent=2));print(rep['visibleHitObjects'])

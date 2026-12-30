"""Cache-only actual native identity/overlap and representative visible first hits
at verified public map No.14 building. Never create duplicate geometry."""
import bpy,json,numpy as np,collections,math
from pathlib import Path
from mathutils import Vector
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;assert 'integrated-static-cache' in bpy.data.filepath
# Public map footprint previously independently identified. Read exact source ring
# from pre-extracted coordinates (public map transform already verified).
D=json.load((P/'west-no14-public-map-local-private.json').open());ring=np.array(D['ring']);mi=ring.min(0);ma=ring.max(0);target=np.array([ma[0],ring[:,1].mean(),15.])
def visnames(c,ok=True):
 ok=ok and not c.hide_render;r={o.name for o in c.objects if ok}
 for x in c.children:r.update(visnames(x,ok))
 return r
names=visnames(s.collection);dep=bpy.context.evaluated_depsgraph_get();out=[]
for o in s.objects:
 if o.type!='MESH' or o.hide_render or o.name not in names:continue
 box=np.array([o.matrix_world@Vector(v)for v in o.bound_box]);lo=box.min(0);hi=box.max(0)
 if np.any(hi[:2]<mi-4)or np.any(lo[:2]>ma+4)or hi[2]<1:continue
 c=(hi+lo)/2
 if np.linalg.norm(c[:2]-ring.mean(0))>180 and not any(x in o.name.lower()for x in ['heritage','bank','union','custom','facade','building']):continue
 out.append(dict(name=o.name,vertices=len(o.data.vertices),faces=len(o.data.polygons),bounds=[lo.tolist(),hi.tolist()],materials=[{'name':m.name,'images':[n.image.name for n in m.node_tree.nodes if n.type=='TEX_IMAGE'and n.image]if m.use_nodes else []}for m in o.data.materials if m]))
def first(O,d,dist=120):
 O=Vector(O);d=Vector(d).normalized();remain=dist
 for _ in range(30):
  hit,loc,n,ix,o,M=s.ray_cast(dep,O,d,distance=remain)
  if not hit:return None
  if not o.hide_render and o.name in names:return dict(name=o.name,point=list(loc),normal=list(n),distance=float((loc-Vector(origin)).length))
  delta=(loc-O).length+.05;O=loc+d*.05;remain-=delta
  if remain<=0:return None
 return None
B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C=json.load((P/'west-no14-heritage-train-cameras-private.json').open());traces=[]
for c in C:
 if c['row']not in (83,86,89):continue
 origin=B@np.array(c['cameraLocalM'])
 for y in np.linspace(mi[1]+2,ma[1]-2,9):
  for z in np.linspace(4,30,7):
   p=np.array([ma[0],y,z]);traces.append(dict(row=c['row'],target=p.tolist(),hit=first(origin,p-origin)))
V=np.array(json.load((R/'original-corridor-third-refined-deck-private.json').open())['vertices']).reshape(-1,31,3);origin=V[160,15]+np.array([0,0,1.65])
for y in np.linspace(mi[1]+2,ma[1]-2,9):
 for z in np.linspace(4,30,7):
  p=np.array([ma[0],y,z]);traces.append(dict(row='walk',target=p.tolist(),hit=first(origin,p-origin)))
rec=dict(nativeNearFootprint=out,visibleDepthProbes=traces,hits=dict(collections.Counter(v['hit']['name']if v['hit']else 'miss'for v in traces)),limits='Exact source public map geographic bounded native identity and render-visible first hits; no geometry or material insertion. Existing foliage and occlusion retained.')
(P/'west-no14-native-identity-audit-private.json').write_text(json.dumps(rec,indent=2));print('native object candidates',[(v['name'],v['vertices'])for v in out]);print('visible hits',rec['hits'],flush=True)

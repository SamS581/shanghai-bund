"""Read-only multi-source lawn visibility test. Sample actual green lawn
pixels in training images only, cast onto present physical scene, and test
two or more independent source masks at each hit. Retain only near-horizontal
surfaces safely outside the existing route. Do not paint walls/crowds/rail."""
import bpy,numpy as np,json,collections
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-canopy-training-cameras-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();M=np.load(R/'northern-lawn-training-masks-private.npz');rows=M['rows'];masks=M['masks'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);route=C[44:62][:,[0,2]];a=route[:-1];d=route[1:]-a
def distance(p):
 t=np.clip(((p-a)*d).sum(1)/np.maximum((d*d).sum(1),1e-9),0,1);return float(np.min(np.linalg.norm(a+t[:,None]*d-p,axis=1)))
rng=np.random.default_rng(2001);records=[];hist=collections.Counter();supporthist=collections.Counter()
for i,m in zip(rows,masks):
 y,x=np.where(m);idx=rng.choice(len(x),min(1000,len(x)),replace=False);uv=np.c_[x[idx],y[idx]];ra=np.c_[(uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(uv))]@A;origin=Vector(B@C[i])
 for r in ra:
  h,l,n,k,o,ma=s.ray_cast(deps,origin,Vector(B@r).normalized(),distance=100)
  if not h:continue
  name=o.name;mat='';hist[(name,'nomat')]+=1
  if o.type=='MESH' and 0<=k<len(o.data.polygons):
   j=o.data.polygons[k].material_index
   if j<len(o.data.materials)and o.data.materials[j]:mat=o.data.materials[j].name
  p=B.T@np.array(l)
  other=[]
  for ii,mm in zip(rows,masks):
   v=(p-C[ii])@A.T
   if v[2]<1:continue
   u,w=np.rint(v[:2]/v[2]*K[0,0]+K[:2,2]).astype(int)
   if 0<=u<mm.shape[1] and 0<=w<mm.shape[0] and mm[w,u]:other.append(int(ii))
  pd=distance(p[[0,2]])
  if len(other)>=3:supporthist[(name,mat,round(float(n.z),1))]+=1
  records.append({'sourceRow':int(i),'surfaceObject':name,'material':mat,'point':p.tolist(),'normalZ':float(n.z),'sourceSupport':other,'routeDistanceM':pd})
sel=[r for r in records if len(r['sourceSupport'])>=3 and r['normalZ']>.75 and r['routeDistanceM']>6 and any(k in r['surfaceObject'].lower()for k in ('deck','ground','terrain','paving','plaza','grass','lawn','verge','landscape','planter','stone')) and not any(k in r['surfaceObject'].lower()for k in ('wall','rail','guard','tree','leaf','person','visitor','bench','cart','lamp'))]
pub={'limits':'Training source green pixel rays onto actual scene, at least three color-mask supports and groundlike surface; remaining source correspondence may be ambiguous. No model change.','testedHits':len(records),'threeViewHits':sum(len(r['sourceSupport'])>=3 for r in records),'eligibleHorizontalHits':len(sel),'topThreeViewSurfaces':[{'object':k[0],'material':k[1],'normalZRound':k[2],'count':v}for k,v in supporthist.most_common(20)],'eligibleMaterialCounts':dict(collections.Counter(r['material']for r in sel))}
(R/'northern-lawn-visible-surface-private.json').write_text(json.dumps(records));(R/'northern-lawn-visible-surface-public.json').write_text(json.dumps(pub,indent=2));print(pub,flush=True)

"""Source-only tree crown color audit. Calibrated rays sampled through actual
rendered physical scene; report per-tree warm and green foliage support in
separate training views. No photographic billboard or scene change."""
import bpy,numpy as np,json,collections
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-canopy-training-cameras-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];G=np.load(R/'northern-autumn-source-color-masks-private.npz');s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);rng=np.random.default_rng(2002)
# Sample classes proportionally without overcounting large regions. Scale to
# actual mask area during aggregate; individual view counts retained.
rec=collections.defaultdict(lambda:collections.defaultdict(lambda:{'warm':0.,'green':0.,'warmSamples':0,'greenSamples':0}))
for row,m in zip(G['rows'],G['classes']):
 for cls,key in [(1,'green'),(2,'warm')]:
  y,x=np.where(m==cls)
  if not len(x):continue
  ids=rng.choice(len(x),min(900,len(x)),replace=False);uv=np.c_[x[ids],y[ids]];ray=np.c_[(uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(uv))]@A;c=Vector(B@C[row]);weight=len(x)/len(ids)
  for d in ray:
   hit,l,n,i,o,ma=s.ray_cast(deps,c,Vector(B@d).normalized(),distance=150)
   if not hit or not o:continue
   name=o.name.lower()
   if o.type!='MESH' or not any(k in name for k in ('leaf','leaves','crown','canopy','foliage')):continue
   r=rec[o.name][str(int(row))];r[key]+=float(weight);r[key+'Samples']+=1
rep={}
for name,v in rec.items():
 q=[]
 for row,r in v.items():
  tot=r['warm']+r['green'];q.append({'view':row,**r,'warmFraction':r['warm']/tot if tot else 0})
 good=[r for r in q if r['warmSamples']+r['greenSamples']>=12]
 if len(good)<2:continue
 rep[name]={'views':q,'viewsWith12PlusSamples':len(good),'medianWarmFraction':float(np.median([r['warmFraction']for r in good])),'minWarmFraction':float(min(r['warmFraction']for r in good))}
(R/'northern-autumn-tree-color-audit-public.json').write_text(json.dumps({'limits':'Approximate training foliage hue masks and current scene ray hits; color classes are not verified individual leaves; partial occlusion/misalignment can bias counts.','trees':rep},indent=2));print({k:(v['viewsWith12PlusSamples'],round(v['medianWarmFraction'],2),round(v['minWarmFraction'],2))for k,v in rep.items()},flush=True)

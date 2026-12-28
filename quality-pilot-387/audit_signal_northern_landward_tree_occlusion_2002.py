"""Actual direct landward source mask ray audit of existing leaf geometry.
Record points on inferred modeled tree crowns where several independent
training photos show neutral building/sky instead. No alteration."""
import bpy,numpy as np,json,collections
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];G=np.load(R/'northern-landward-vegetation-class-mask-private.npz');rows,masks=G['rows'],G['masks'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);rng=np.random.default_rng(2002);hist=collections.defaultdict(lambda:collections.defaultdict(lambda:{'neutral':0.,'vegetation':0.,'neutralSamples':0,'vegetationSamples':0}));hits=[]
def classify(p):
 q=[]
 for i,m in zip(rows,masks):
  v=(p-C[i])@A.T
  if v[2]<1:continue
  x,y=np.rint(v[:2]/v[2]*K[0,0]+K[:2,2]).astype(int)
  if 0<=x<m.shape[1] and 0<=y<m.shape[0] and m[y,x]:q.append((int(i),int(m[y,x])))
 return q
for row,m in zip(rows,masks):
 for cls,key in [(1,'vegetation'),(2,'neutral')]:
  y,x=np.where(m==cls);ids=rng.choice(len(x),min(1000,len(x)),replace=False);uv=np.c_[x[ids],y[ids]];ray=np.c_[(uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(uv))]@A;c=Vector(B@C[row]);weight=len(x)/len(ids)
  for d in ray:
   hit,l,n,i,o,ma=s.ray_cast(deps,c,Vector(B@d).normalized(),distance=130)
   if not hit or not o:continue
   name=o.name.lower()
   if o.type!='MESH' or not any(k in name for k in ('leaf','leaves','crown','canopy','foliage')):continue
   r=hist[o.name][str(int(row))];r[key]+=float(weight);r[key+'Samples']+=1
   if cls==2:
    p=B.T@np.array(l);q=classify(p);ne=[i for i,k in q if k==2];ve=[i for i,k in q if k==1]
    if len(ne)>=3 and len(ve)<=1:hits.append({'object':o.name,'point':p.tolist(),'neutralTrainingViews':ne,'vegetationTrainingViews':ve})
rep={}
for name,v in hist.items():
 q=[]
 for row,r in v.items():
  tot=r['neutral']+r['vegetation'];q.append({'view':row,**r,'neutralFraction':r['neutral']/tot if tot else 0})
 good=[r for r in q if r['neutralSamples']+r['vegetationSamples']>=12]
 if len(good)<2:continue
 rep[name]={'views':q,'viewsWith12PlusSamples':len(good),'medianNeutralFraction':float(np.median([r['neutralFraction']for r in good])),'minNeutralFraction':float(min(r['neutralFraction']for r in good)),'threePlusNeutralPoints':sum(h['object']==name for h in hits)}
(R/'northern-landward-tree-neutral-hits-private.json').write_text(json.dumps(hits));(R/'northern-landward-tree-occlusion-public.json').write_text(json.dumps({'limits':'Actual scene leaf ray hits against approximate training source masks; neutral correspondence requires at least three photos and at most one vegetation vote. Not a survey or automatic tree deletion.','trees':rep},indent=2));print({k:(v['viewsWith12PlusSamples'],round(v['medianNeutralFraction'],2),v['threePlusNeutralPoints'])for k,v in rep.items()},flush=True)

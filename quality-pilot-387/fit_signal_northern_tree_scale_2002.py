"""Training-only bounded scale trials around actual existing root positions
for inferred oversized trees, using source-landward silhouette classifications.
No reserve access, no root teleportation. Surface samples do not model
self-occlusion, so candidates require actual rendered validation."""
import numpy as np,json
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];G=np.load(R/'northern-landward-vegetation-class-mask-private.npz');rows,masks=G['rows'],G['masks'];P=np.load(R/'northern-tree-samples-private.npz');O=json.loads((R/'northern-landward-tree-occlusion-public.json').read_text())['trees'];pub={}
for j in (3,4,5):
 name=f'1947 inferred northern tree {j:02d} leaves';prior=O.get(name)
 if not prior or prior['viewsWith12PlusSamples']<3:continue
 root=P[f'root{j:02d}'];xi=P[f'tree{j:02d}'];trials=[]
 for sx in (.55,.65,.75,.85,1.):
  for sy in (.40,.50,.60,.70,.80,.90,1.):
   pts=root+(xi-root)*np.array([sx,sy,sx]);vals=[]
   for i,mask in zip(rows,masks):
    d=(pts-C[i])@A.T;uv=np.rint(d[:,:2]/np.maximum(d[:,2,None],1e-6)*K[0,0]+K[:2,2]).astype(int);x,y=uv.T;ok=(d[:,2]>1)&(x>=0)&(x<mask.shape[1])&(y>=0)&(y<mask.shape[0]);cls=mask[y[ok],x[ok]];good=cls>0
    if good.sum()<100:continue
    vals.append({'row':int(i),'classified':int(good.sum()),'neutralFraction':float(np.mean(cls[good]==2)),'vegFraction':float(np.mean(cls[good]==1))})
   if len(vals)<3:continue
   neutral=float(np.median([v['neutralFraction']for v in vals]));score=neutral+.10*(1-sx)+.10*(1-sy)
   trials.append({'sx':sx,'sy':sy,'views':len(vals),'medianNeutral':neutral,'score':score,'perView':vals})
 if not trials:continue
 baseline=next((v for v in trials if v['sx']==v['sy']==1),None);best=min(trials,key=lambda q:q['score'])
 if not baseline:continue
 pub[str(j)]={'baseline':baseline,'candidate':best,'allTrials':[{'sx':v['sx'],'sy':v['sy'],'medianNeutral':v['medianNeutral'],'views':v['views']}for v in trials]}
 print(j,'base',baseline['medianNeutral'],'best',best['sx'],best['sy'],best['medianNeutral'])
(R/'northern-tree-scale-fit-public.json').write_text(json.dumps({'limits':'Model point samples, not actual current-visible pixels; source neutral/vegetation masks, bounded existing-root scale hypothesis only. Reserve actual render required.','trees':pub},indent=2))

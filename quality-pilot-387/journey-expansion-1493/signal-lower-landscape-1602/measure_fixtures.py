"""Manual static correspondences in independent training camera crops
of a distinctive bin, tree pit, and bench. Accept point only when source
projection and leave-one-out residual are bounded; no assumed survey."""
import numpy as np,json
from make_ground_crops import C,basis,project,W,H,F,OUT
# Picks from 68,69,70,71,72 rectified source images. The nearest
# illuminated tower plaza lower terrace is visible over the upper rail.
obs={
'dark_strip_near_left':[(68,151,606.5),(69,226,550.5),(70,255.5,505.5)],
'dark_strip_near_right':[(68,259,631),(69,311,568.5),(70,308,516)],
'bin_top_left':[(68,128,486),(69,188,464),(70,222,446),(71,250,428),(72,284,421)],
'bin_top_right':[(68,156,480),(69,210,459),(70,239,443),(71,264,426),(72,295,419)],
'bin_base_left':[(68,128,510),(69,188,486),(70,222,466),(71,250,445)],
'tree_pit_center':[(68,182,509),(69,234,485),(70,267,465),(71,293,445),(72,315,435)],
'bench_near_left':[(68,200,474),(69,244,453),(70,273,439),(71,299,426),(72,316,420)],
'bench_near_right':[(68,270,486),(69,297,465),(70,326,449),(71,341,436),(72,357,426)]
}
def fit(v):
 ds=[];cs=[]
 for i,x,y in v:
  f,r,u=basis(i);q=f+(x+.5-W/2)/F*r+(H/2-y-.5)/F*u;q/=np.linalg.norm(q);ds.append(np.eye(3)-np.outer(q,q));cs.append(C[i])
 A=np.array(ds);q=np.linalg.solve(A.sum(0),np.einsum('nij,nj->i',A,cs));e=[float(np.linalg.norm(project(i,q)-[x,y]))for i,x,y in v];return q,e
res={}
for k,v in obs.items():
 q,e=fit(v);loo=[float(np.linalg.norm(project(i,fit(v[:j]+v[j+1:])[0])-[x,y]))for j,(i,x,y) in enumerate(v)];res[k]={'xyz':q.tolist(),'observations':len(v),'medianPx':float(np.median(e)),'maxPx':float(max(e)),'medianLOOPx':float(np.median(loo)),'maxLOOPx':float(max(loo)),'accepted':bool(np.median(e)<3.5 and np.median(loo)<5. and max(loo)<10)}
 print(k,res[k],flush=True)
(OUT/'lower-fixture-observations-private.json').write_text(json.dumps(obs,indent=2));(OUT/'lower-fixture-measurements-public.json').write_text(json.dumps({'features':res,'limits':'Manual static feature picks in training source; LOO from same camera group, not independent photo validation. Reject uncertain geometry.'},indent=2))

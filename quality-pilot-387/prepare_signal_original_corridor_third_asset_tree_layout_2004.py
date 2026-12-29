"""Source-scope approximate crown envelopes for a licensed broadleaf tree
proxy. Clustering constrains positions and native crown extent; species,
root position, branch geometry and each tree count inferred. No claim of
exact tree scans. Separate licensed proxy vs prior measured hull trial."""
import numpy as np,json
from scipy.spatial import cKDTree
from scipy.cluster.vq import kmeans2
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-third-canopy-colored-voxels-private.npz');P=D['world'];F=json.load(open(R/'original-corridor-third-refined-deck-private.json'));V=np.asarray(F['vertices']).reshape(-1,31,3);ss=np.linspace(F['stationStart'],F['stationEnd'],len(V));center=V[:,15];edge=V[:,-1];tree=cKDTree(center[:,:2]);_,idx=tree.query(P[:,:2]);st=ss[idx];U=edge[:,:2]-center[:,:2];U/=np.linalg.norm(U,axis=1)[:,None];lat=np.sum((P[:,:2]-edge[idx,:2])*U[idx],axis=1);height=P[:,2]-edge[idx,2];seed=[]
for s0 in np.arange(ss[0]+2.8,ss[-1],5.6):
 m=(abs(st-s0)<3)&(height>2.8)
 if m.sum()>60:seed.append(np.median(P[m,:2],axis=0))
cent,labels=kmeans2(P[:,:2],np.asarray(seed),minit='matrix',iter=25,missing='warn');anchors=json.load(open(R/'original-corridor-third-trunk-constraints-private.json'))['trunks'];A=np.array([q['sourcePeak']for q in anchors]);out=[];rng=np.random.default_rng(1220)
for j,c in enumerate(cent):
 m=labels==j
 if m.sum()<60:continue
 p=P[m];q=np.percentile(p,[8,92],axis=0);extent=q[1]-q[0];loc=np.median(p,axis=0);k=int(np.argmin(np.linalg.norm(center[:,:2]-loc[:2],axis=1)));z=ss[k]
 # explicit plaza wall is nearer than the planted tree row
 off=float((loc[:2]-edge[k,:2])@U[k]);wall=json.load(open(R/'original-corridor-third-wall-fit-private.json'));w=np.interp(z,[r['station']for r in wall['records']],[r['offsetM']for r in wall['records']])
 if 183.5<z<223 and off<w+.25:loc[:2]+=U[k]*(w+.25-off)
 if not 183.5<z<223 and off<5.3:loc[:2]+=U[k]*(5.3-off)
 ai=int(np.argmin(np.linalg.norm(A[:,:2]-loc[:2],axis=1))) if len(A) else -1;use=ai>=0 and np.linalg.norm(A[ai,:2]-loc[:2])<2.4
 base=A[ai,:2] if use else loc[:2];out.append(dict(center=loc[:2].tolist(),baseXY=base.tolist(),rootInferred=not use,topZ=float(q[1,2]+.25),bottomSourceZ=float(q[0,2]),crownExtentM=np.clip(extent[:2]*1.20,3.2,10.2).tolist(),sourceCells=int(m.sum()),yaw=float(rng.uniform(-np.pi,np.pi)),station=float(z)))
(R/'original-corridor-third-asset-tree-layout-private.json').write_text(json.dumps(dict(placements=out,sourceCells=len(P),limits='Approximate broadleaf proxy clusters from measured crown cells; no exact species, count or root survey. Positions sampled from available source evidence.'),indent=2));print('asset tree canopy clusters',len(out),'source anchored trunks',sum(not q['rootInferred']for q in out),'cells',sum(q['sourceCells']for q in out))

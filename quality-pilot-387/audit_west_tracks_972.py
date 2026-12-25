"""Compare measured 971 static tracks with the exported subset of selected
generic/authored vertical building surfaces. A missing nearby face is an
audit signal, NOT a missing-building claim (new bespoke groups are outside
this export). Cluster significant discrepancies to guide source-identifiable
shape work rather than projecting color onto the wrong box."""
from pathlib import Path
import json,numpy as np
from scipy.spatial import cKDTree
p=Path('quality-pilot-387');d=p/'west-long-baseline-971';D=np.load(d/'static-west-tracks-private.npz');X=D['positions'];Q=D['quality'];world=json.load(open(p/'west-context-959-faces-private.json'));dist=np.full(len(X),np.inf);owner=np.full(len(X),-1,dtype=int)
for j,q in enumerate(world):
 V=np.asarray(q['verticesWorldM'])
 for ids in q['faces']:
  if len(ids)<3:continue
  v=V[ids];n=np.cross(v[1]-v[0],v[2]-v[0]);l=np.linalg.norm(n)
  if l<1e-6:continue
  n/=l
  if abs(n[1])>.2:continue
  t=np.cross([0,1,0],n);t/=np.linalg.norm(t);u=v@t;y=v[:,1];x=X@t
  if np.ptp(u)<2 or np.ptp(y)<3:continue
  e=np.abs((X-v[0])@n);m=(x>=u.min()-1)&(x<=u.max()+1)&(X[:,1]>=y.min()-1)&(X[:,1]<=y.max()+1)&(e<dist);dist[m]=e[m];owner[m]=j
un=(dist>3)&(X[:,1]>10)
idx=np.flatnonzero(un);pts=X[idx]
# simple connected clusters, 7m radius in horizontal and 10m vertically;
# not a claim of object membership.
scale=pts/[7,12,7];tree=cKDTree(scale);seen=set();groups=[]
for i in range(len(pts)):
 if i in seen:continue
 stack=[i];seen.add(i);cl=[]
 while stack:
  k=stack.pop();cl.append(k)
  for j in tree.query_ball_point(scale[k],1.):
   if j not in seen:seen.add(j);stack.append(j)
 if len(cl)<5:continue
 z=pts[cl];ids=idx[cl];groups.append({'points':len(cl),'medianWorldM':np.median(z,axis=0).tolist(),'boundsMinM':z.min(0).tolist(),'boundsMaxM':z.max(0).tolist(),'medianReprojectionPx':float(np.median(Q[ids,2])),'medianBaselineM':float(np.median(Q[ids,1]))})
groups.sort(key=lambda q:-q['points'])
r={'trackCount':len(X),'within1MOfExportedSubset':int((dist<=1).sum()),'within3MOfExportedSubset':int((dist<=3).sum()),'outside3MAndHeightAbove10':int(un.sum()),'spatialGroups':groups,'limits':'Nearest plane rectangular-bounds test over selected export subset only. Bespoke authored 873/887/921/894/etc and projected texture depth are not necessarily represented. Source-identify each group before replacement.'}
(d/'west-tracks-972-public.json').write_text(json.dumps(r,indent=2));print(r)

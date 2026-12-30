"""Freeze only connected cross-camera corroborated measured vegetation voxel clusters.
No crown/trunk extrapolation and no held semantic access."""
import collections,json,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
P=Path.cwd();A=np.load(P/'west-street-tree-measured-points-private.npz')['points'];V=np.floor(A[:,:3]/.4).astype(int);by=collections.defaultdict(set);counts=collections.Counter()
for k,row in zip(V,A[:,3]):by[tuple(k)].add(int(row));counts[tuple(k)]+=1
L=json.load((P/'west-no14-street-lamps-frozen-private.json').open())['lamps'];lamp=np.array(L[0]['point']);ks=sorted(k for k,s in by.items()if len(s)>=3 and np.linalg.norm((np.array(k[:2])+.5)*.4-lamp[:2])<=12)
Q=(np.array(ks)+.5)*.4;pairs=np.array(list(cKDTree(Q).query_pairs(.95)));N=len(Q);m=coo_matrix((np.ones(len(pairs)),(pairs[:,0],pairs[:,1])),shape=(N,N));n,l=connected_components(m,directed=False)
out=[]
for k,c in collections.Counter(l).most_common():
 if c<20:continue
 ii=np.where(l==k)[0];pts=Q[ii];vv=[ks[i]for i in ii];rows=set(r for v in vv for r in by[v]);out.append(dict(id=f'A{len(out)+1}',voxelCenters=pts.tolist(),voxelKeys=[list(map(int,v))for v in vv],voxelCount=int(c),sourceDepthPointCount=sum(counts[v]for v in vv),sourceCameras=len(rows),minimumCamerasPerVoxel=3,bounds=[pts.min(0).tolist(),pts.max(0).tolist()],center=pts.mean(0).tolist(),crownGroundConnectivityObserved=bool(pts[:,2].min()<-1.8)))
print([(x['id'],x['voxelCount'],x['sourceDepthPointCount'],x['sourceCameras'],x['crownGroundConnectivityObserved'])for x in out])
report=dict(voxelM=.4,connectivityM=.95,minimumVoxelCount=20,clusters=out,heldGate={'minimumViews':2,'minimumProjectedVegetationPrecision':.75,'maximumSkyIntrusion':.05,'minimumProjectedAreaPxPerView':100},limits='Connected occupied measured vegetation voxels only; no inferred trunk, crown hull, species or exact leaf shape. Original held source images untouched. Ground connection must be separately measured.')
(P/'west-street-tree-clusters-frozen-private.json').write_text(json.dumps(report,indent=2))

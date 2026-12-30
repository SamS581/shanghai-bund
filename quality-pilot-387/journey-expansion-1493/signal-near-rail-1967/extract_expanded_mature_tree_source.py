"""Expand the source-only depth neighborhood around the frozen measured A1
cluster; previous lamp-radius truncation may have cut a real mature crown.
No native scene, held image, or trunk inference."""
import io,json,zipfile,numpy as np,collections
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);D=json.load((P/'west-street-tree-clusters-frozen-private.json').open());C=np.asarray(D['clusters'][0]['center']);Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];all=[]
for row in range(68,99):
 p=poses[row]
 if p['role']!='train':continue
 d=np.load(io.BytesIO(Z.read(f'depth/{p["id"]}.npz')));h,w=d['shape'];y,x=np.divmod(d['index'],w);theta=((x+.5)/w-.5)*2*np.pi;e=(.5-(y+.5)/h)*np.pi;l=np.stack([-np.sin(theta)*np.cos(e),np.sin(e),np.cos(theta)*np.cos(e)],-1);r=l@np.array(p['rotationCameraToWorld']).T;world=(np.array(p['cameraLocalM'])+r*d['depth'][:,None])@B.T
 lab=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{p["id"]}-labels.png'))));lh,lw=lab.shape;cl=lab[np.clip(((y+.5)/h*lh).astype(int),0,lh-1),np.clip(((x+.5)/w*lw).astype(int),0,lw-1)]
 near=np.linalg.norm(world[:,:2]-C[:2],axis=-1);gate=(cl==8)&(d['agree']>=2)&(d['depth']>=5)&(d['depth']<=70)&(world[:,2]>=-4.5)&(world[:,2]<=14)&(near<=8)
 q=world[gate];
 if len(q):all.append(np.c_[q,np.full(len(q),row),d['agree'][gate],d['depth'][gate]])
A=np.concatenate(all);np.savez_compressed(P/'west-tree-A1-expanded-depth-private.npz',points=A);V=np.floor(A[:,:3]/.4).astype(int);by=collections.defaultdict(set);counts=collections.Counter()
for k,row in zip(V,A[:,3]):by[tuple(k)].add(int(row));counts[tuple(k)]+=1
ks=sorted(k for k,v in by.items()if len(v)>=3);Q=(np.array(ks)+.5)*.4;pairs=np.array(list(cKDTree(Q).query_pairs(.95)));N=len(Q);m=coo_matrix((np.ones(len(pairs)),(pairs[:,0],pairs[:,1])),shape=(N,N));n,l=connected_components(m,directed=False)
old=set(map(tuple,D['clusters'][0]['voxelKeys']));out=[]
for k,c in collections.Counter(l).most_common():
 if c<20:continue
 ii=np.where(l==k)[0];pts=Q[ii];vv=[ks[i]for i in ii];rows=set(r for v in vv for r in by[v]);overlap=len(old.intersection(vv));out.append(dict(voxelCount=int(c),sourceDepthPointCount=sum(counts[v]for v in vv),sourceCameras=len(rows),overlapOldA1=overlap,voxelCenters=pts.tolist(),voxelKeys=[list(map(int,v))for v in vv],bounds=[pts.min(0).tolist(),pts.max(0).tolist()],lowestPointM=float(pts[:,2].min())))
print('points',len(A),'qualified voxels',len(ks),[(x['voxelCount'],x['overlapOldA1'],x['lowestPointM'])for x in out]);(P/'west-tree-A1-expanded-clusters-private.json').write_text(json.dumps(dict(clusters=out,limits='Expanded source-only measured occupied vegetation. Connected coarse voxel volume does not establish root/trunk or species; independent held and native overlap required.'),indent=2))

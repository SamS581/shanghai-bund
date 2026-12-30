"""Recover original measured vegetation stereo around source-confirmed missing
western street lamp neighborhoods. No invented tree geometry or source imagery."""
import io,json,zipfile,numpy as np,collections
from pathlib import Path
from PIL import Image
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);L=json.load((P/'west-no14-street-lamps-frozen-private.json').open());lamps=np.array([q['point']for q in L['lamps']]);Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses']
# Training-only subset; independent stereo-source training cameras withheld
# for a separate measured depth consistency audit, not original held colors.
all=[];rows=[]
for row in range(68,99):
 p=poses[row]
 if p['role']!='train':continue
 d=np.load(io.BytesIO(Z.read(f'depth/{p["id"]}.npz')));h,w=d['shape'];y,x=np.divmod(d['index'],w);theta=((x+.5)/w-.5)*2*np.pi;e=(.5-(y+.5)/h)*np.pi;l=np.stack([-np.sin(theta)*np.cos(e),np.sin(e),np.cos(theta)*np.cos(e)],-1);r=l@np.array(p['rotationCameraToWorld']).T;world=(np.array(p['cameraLocalM'])+r*d['depth'][:,None])@B.T
 lab=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{p["id"]}-labels.png'))));lh,lw=lab.shape;cl=lab[np.clip(((y+.5)/h*lh).astype(int),0,lh-1),np.clip(((x+.5)/w*lw).astype(int),0,lw-1)]
 # Vegetation only, cross-supported stereo, 12m neighborhoods and modeled-grade bound.
 near=np.linalg.norm(world[:,None,:2]-lamps[None,:,:2],axis=-1)
 gate=(cl==8)&(d['agree']>=2)&(d['depth']>=12)&(d['depth']<=85)&(world[:,2]>=-3.7)&(world[:,2]<=12)&(near.min(1)<=12)
 q=world[gate];idx=np.argmin(near[gate],axis=1)
 if len(q):all.append(np.c_[q,np.full(len(q),row),idx,d['agree'][gate],d['depth'][gate]]);rows.append(row);print(row,len(q),np.bincount(idx,minlength=2),flush=True)
A=np.concatenate(all)if all else np.empty((0,7));np.savez_compressed(P/'west-street-tree-measured-points-private.npz',points=A,columns=np.array(['x','y','z','row','nearestLamp','agree','depth']))
print('total',len(A),'source cameras',len(rows))
# Cross-camera corroboration per coarse 0.4m world voxel; no claim of exact leaf mesh.
V=np.floor(A[:,:3]/.4).astype(int);by=collections.defaultdict(set)
for k,row in zip(V,A[:,3]):by[tuple(k)].add(int(row))
support=np.array([len(by[tuple(k)])for k in V]);print('>=3 source refs',int((support>=3).sum()),'voxels',sum(len(s)>=3 for s in by.values()))
for i in range(2):
 a=A[(A[:,4]==i)&(support>=3)];print('lamp region',i,len(a),'z',np.round(np.percentile(a[:,2],[5,50,95]),2)if len(a)else [])

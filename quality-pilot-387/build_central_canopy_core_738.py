"""Build an irregular, bounded 3D inner foliage core from previously
cross-supported training points, to suppress implausibly transparent mature
tree crowns while retaining real leaf/branch instances on top. Reconstruct
only near supported centers; no new tree/trunk or unseen volume claim."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter,binary_closing,generate_binary_structure
p=Path('quality-pilot-387');out=p/'central-canopy-738';out.mkdir(exist_ok=True)
D=np.load(p/'central-canopy-703/dense-canopy-candidates-private.npz');X=D['positions'];X=X[(X[:,2]>57)&(X[:,2]<105)];prev=np.load(p/'measured-leaf-clusters-482.npz')['positions'];prev=prev[(prev[:,2]>57)&(prev[:,2]<105)&(prev[:,1]>1.8)];X=np.vstack([X,prev])
# Build only around locally dense support, not isolated leaves.
T=cKDTree(X);count=T.query_ball_point(X,1.05,return_length=True);X=X[count>=6];print('dense core anchors',len(X),flush=True)
pitch=.275;origin=np.floor((X.min(0)-1.3)/pitch)*pitch;hi=np.ceil((X.max(0)+1.3)/pitch)*pitch;shape=np.round((hi-origin)/pitch).astype(int)+1
idx=np.round((X-origin)/pitch).astype(int);grid=np.zeros(tuple(shape),'f4');np.add.at(grid,tuple(idx.T),1.)
# Irregular union of dense supported neighborhoods. Isosurface radius capped
# by distance to anchor and minimum local three-dimensional support.
dens=gaussian_filter(grid,1.15,mode='constant');from scipy.ndimage import distance_transform_edt
dist=distance_transform_edt(grid==0,sampling=pitch);occ=(dens>.024)&(dist<.65)
occ=binary_closing(occ,structure=generate_binary_structure(3,1),iterations=1)&(dist<.65)
# Generate boundary quads of this measured-neighborhood core. Shared vertices
# and mild Laplacian smoothing avoid obvious voxels without inflating bounds.
V=[];F=[];lookup={}
corns=[
 ([1,0,0],[[1,0,0],[1,1,0],[1,1,1],[1,0,1]]),
 ([-1,0,0],[[0,0,0],[0,0,1],[0,1,1],[0,1,0]]),
 ([0,1,0],[[0,1,0],[0,1,1],[1,1,1],[1,1,0]]),
 ([0,-1,0],[[0,0,0],[1,0,0],[1,0,1],[0,0,1]]),
 ([0,0,1],[[0,0,1],[1,0,1],[1,1,1],[0,1,1]]),
 ([0,0,-1],[[0,0,0],[0,1,0],[1,1,0],[1,0,0]])]
A=np.argwhere(occ);print('occupied core voxels',len(A),flush=True)
for direction,corner in corns:
 N=A+direction;inside=((N>=0)&(N<shape)).all(1);nocc=np.zeros(len(A),bool);nocc[inside]=occ[tuple(N[inside].T)]
 for cell in A[~nocc]:
  face=[]
  for x in corner:
   key=tuple((cell+np.array(x)).tolist());i=lookup.get(key)
   if i is None:i=len(V);lookup[key]=i;V.append(key)
   face.append(i)
  F.append(face)
V=np.array(V,dtype='f4')*pitch+origin-pitch*.5;F=np.array(F,'i4')
# Two gentle smoothing steps, preserving the measured-neighborhood cap.
edges=np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,3]],F[:,[3,0]]]),axis=1),axis=0);a,b=edges.T;degree=np.bincount(np.r_[a,b],minlength=len(V));base=V.copy()
for _ in range(2):
 acc=np.zeros_like(V);np.add.at(acc,a,V[b]);np.add.at(acc,b,V[a]);V=.58*V+.42*acc/np.maximum(degree[:,None],1)
# Collect actual RGB observations only from the training depth rays, restricting
# to the supported central canopy and accepting semantic foliage only.
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and 20<q['cameraLocalM'][2]<145];points=[];colors=[]
for q in poses:
 id=q['id'];d=np.load(Path('capture/depth')/(id+'.npz'));h,w=d['shape'];idx=d['index'];v,u=np.divmod(idx,w);lon=(u+.5)/w*2*np.pi;lat=(.5-(v+.5)/h)*np.pi;ray=np.stack([np.sin(lon)*np.cos(lat),np.sin(lat),-np.cos(lon)*np.cos(lat)],-1);Y=(ray@np.array(q['rotationCameraToWorld']).T)*d['depth'][:,None]+q['cameraLocalM'];L=np.asarray(Image.open(Path('capture/train')/(id+'-labels.png')));l=L[np.clip(((v+.5)/h*L.shape[0]).astype(int),0,L.shape[0]-1),np.clip(((u+.5)/w*L.shape[1]).astype(int),0,L.shape[1]-1)];I=np.asarray(Image.open(Path('capture/train')/(id+'-rgb.webp')).convert('RGB'));rgb=I[np.clip(((v+.5)/h*I.shape[0]).astype(int),0,I.shape[0]-1),np.clip(((u+.5)/w*I.shape[1]).astype(int),0,I.shape[1]-1)]
 sel=(l==8)&(d['agree']>=1)&(Y[:,0]>-22)&(Y[:,0]<13)&(Y[:,1]>1.8)&(Y[:,1]<19)&(Y[:,2]>57)&(Y[:,2]<105)&(d['depth']<45)
 points.append(Y[sel]);colors.append(rgb[sel]/255.)
P=np.concatenate(points);rgb=np.concatenate(colors);tree=cKDTree(P);d,ix=tree.query(V,k=8);c=np.median(rgb[ix],axis=1);c=np.clip(c,0,1)
# Actual dark canopy colors are camera radiance rather than calibrated
# albedo. Leave source color and distance for a bounded mode-specific shader.
np.savez_compressed(out/'canopy-core-private.npz',vertices=V.astype('f4'),quads=F,observedRGB=c.astype('f4'),nearestDepthM=d[:,0].astype('f4'))
report={'denseSupportCenters':len(X),'gridPitchM':pitch,'occupiedVoxels':len(A),'vertices':len(V),'quads':len(F),'medianNearestObservedDepthM':float(np.median(d[:,0])),'p95NearestObservedDepthM':float(np.percentile(d[:,0],95)),'medianObservedRGB':np.median(c,axis=0).tolist(),'limits':'Approximate foliage opacity core, tightly bounded by measured clustered training voxels; no exact leaf/branch survey. Preserve actual 3D CC0 foliage around core. Must validate rendered appearance and avoid visible solid blobs.'};(out/'fit-report-public.json').write_text(json.dumps(report,indent=2));print(report,flush=True)

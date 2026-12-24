"""Interior foliage backing: shared voxels from multi-view static vegetation
surface points. No generic invented tree placement, no holdout imagery.
One-cell closure/erosion and interpolated colors are inferred, not a scan."""
import numpy as np,json,struct
from pathlib import Path
from scipy.ndimage import gaussian_filter,binary_closing,binary_opening,distance_transform_edt,label
from scipy.spatial import cKDTree
root=Path('foliage-backing-275');root.mkdir(exist_ok=True)
a=np.load('west-static-samples.npy',mmap_mode='r')
q=a[(a[:,5]==8)&(a[:,4]>1.45)&(a[:,4]<15.5)&(a[:,3]<-4.4)&(a[:,3]>-38)&(a[:,7]>=2)]
print('eligible',len(q),flush=True)
# Coordinates: relative route x, actual y height above fitted ground, global z.
P=q[:,[3,4,2]].astype(np.float32);step=.40;origin=np.floor(P.min(0)/step)*step-step*3;K=np.floor((P-origin)/step).astype(np.int32);shape=(K.max(0)+4).tolist();ids=np.ravel_multi_index(K.T,shape);distinct=np.unique(np.stack([ids,q[:,6].astype(np.int32)],-1),axis=0);sup=np.bincount(distinct[:,0],minlength=np.prod(shape)).reshape(shape);counts=np.bincount(ids,minlength=np.prod(shape)).reshape(shape)
observed=(sup>=2)&(counts>=4);print('grid',shape,'observed',observed.sum(),flush=True)
# Occupancy only near multi-view evidence; a tightly bounded smooth closure.
density=gaussian_filter(observed.astype(np.float32),.82);occ=(density>.30)&(distance_transform_edt(~observed)<1.75)
occ|=observed&(density>.19);occ=binary_closing(occ,iterations=1)&(distance_transform_edt(~observed)<1.75)
cc,n=label(occ);size=np.bincount(cc.ravel());occ&=(size[cc]>=10)&(cc>0);print('occupied',occ.sum(),flush=True)
# Faces at cell boundary. Smooth shared vertices once, no expansion.
verts=[];faces=[]
normals=[(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]
corners=[[[0,0,0],[0,0,1],[0,1,0],[0,1,1]],[[1,0,0],[1,1,0],[1,0,1],[1,1,1]],[[0,0,0],[1,0,0],[0,0,1],[1,0,1]],[[0,1,0],[0,1,1],[1,1,0],[1,1,1]],[[0,0,0],[0,1,0],[1,0,0],[1,1,0]],[[0,0,1],[1,0,1],[0,1,1],[1,1,1]]]
for d,co in zip(normals,corners):
 axis=int(np.flatnonzero(d)[0]);shift=-d[axis];adj=np.roll(occ,shift,axis=axis)
 # boundary is padded by at least 3 cells.
 ix=np.argwhere(occ&~adj);v=ix[:,None,:]+np.asarray(co)[None,:,:];base=np.arange(len(ix))*4+sum(len(x) for x in verts);faces.append(np.concatenate([base[:,None]+[0,1,2],base[:,None]+[1,3,2]]));verts.append(v.reshape(-1,3))
V,inv=np.unique(np.concatenate(verts),axis=0,return_inverse=True);F=inv[np.concatenate(faces)].reshape(-1,3);V=V.astype(np.float32)
edges=np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0);E=np.concatenate([edges,edges[:,::-1]]);sums=np.column_stack([np.bincount(E[:,0],weights=V[E[:,1],k],minlength=len(V)) for k in range(3)]);deg=np.bincount(E[:,0],minlength=len(V));V=.78*V+.22*sums/np.maximum(deg[:,None],1);relative=V*step+origin
# Actual observed static color, nearest points within measured canopy.
sub=q[::2];tree=cKDTree(sub[:,[3,4,2]]);dist,ix=tree.query(relative,k=8,workers=4);w=1/(.15+dist**2);col=np.sum(sub[ix,8:11]*w[...,None],axis=1)/w.sum(1)[:,None]/255;col=np.clip(col,0,1)
route=json.load(open('bund-progress/data/reconstruction/mapillary-route-490.json'));C=np.array([v['pose']['cameraLocalM'] for v in route['views']]);C=C[np.argsort(C[:,2])];z=relative[:,2];x=relative[:,0]+np.interp(z,C[:,2],C[:,0]);g=route['ground'];a,b,c=g['planeYXZ'];y=a*x+b*z+c
for band in g.get('planeBands',[]):
 a,b,c=band['planeYXZ'];l,h=band['blendZ'];t=np.clip((z-l)/(h-l),0,1);t=t*t*(3-2*t);y=(1-t)*y+t*(a*x+b*z+c)
xyz=np.stack([x,y+relative[:,1],z],-1).astype('<f4');file=root/'foliage-backing.bin'
with open(file,'wb') as f:f.write(struct.pack('<II',len(xyz),F.size));xyz.tofile(f);col.astype('<f4').tofile(f);F.astype('<u4').tofile(f)
report={'source':'andreymaznyak / Mapillary CC BY-SA4.0 shared actual static vegetation stereo points','eligiblePoints':len(q),'voxelSizeM':step,'multiViewVoxels':int(observed.sum()),'interiorCells':int(occ.sum()),'vertices':len(V),'triangles':len(F),'bounds':[[float(v) for v in xyz.min(0)],[float(v) for v in xyz.max(0)]],'file':file.name,'limits':'Measured static semantic foliage samples support a smoothed interior backing. Bounded occupancy closure, color interpolation, heights of unobserved parts inferred. No holdout use.'};json.dump(report,open(root/'report.json','w'),indent=2);print(report,flush=True)

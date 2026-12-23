"""Fuse static near-field vegetation and wall/building measurements into
geographic colored surfels. No provider sparse points, heldout pixels or
monocular completion are used. Surfel radius is an inferred display extent.
"""
import argparse,gzip,json,struct
from pathlib import Path
import numpy as np,cv2
from scipy.spatial import cKDTree
p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('fine',type=Path);p.add_argument('ground',type=Path);p.add_argument('out',type=Path);p.add_argument('report',type=Path);a=p.parse_args()
poses=[p for p in json.load(open(a.prepared/'poses.json'))['poses'] if p['role']=='train'];assert len(poses)==10
pa,pb,pc=json.load(open(a.ground/'ground.json'))['planeYXZ'];P=[];C=[];K=[];A=[];L=[]
for i,q in enumerate(poses):
 d=np.load(a.fine/(q['id']+'-fine.npz'));v=d['world'];lab=d['lab'];h=v[...,1]-(pa*v[...,0]+pb*v[...,2]+pc)
 # Near-landscape/static boundary: reject road, travelers, lights and water.
 # Restrict west of the physical promenade to avoid near-person label leakage.
 ok=d['valid']&np.isin(lab,[2,3,8])&(v[...,0]>-22)&(v[...,0]<-.8)&(v[...,2]>-77)&(v[...,2]<-9)&(h>.20)&(h<15)
 img=cv2.cvtColor(cv2.imread(str(a.prepared/(q['id']+'-rgb.webp'))),cv2.COLOR_BGR2RGB);img=cv2.resize(img,(v.shape[1],v.shape[0]),interpolation=cv2.INTER_AREA)
 P.append(v[ok]);C.append(img[ok]);K.append(np.full(ok.sum(),i));A.append(d['agree'][ok]);L.append(lab[ok])
P=np.concatenate(P).astype(np.float32);C=np.concatenate(C).astype(np.float32)/255;K=np.concatenate(K);A=np.concatenate(A);L=np.concatenate(L)
vsize=.085;voxel=np.floor(P/vsize).astype(np.int32);keys,ix=np.unique(voxel,axis=0,return_inverse=True);n=len(keys);count=np.bincount(ix,minlength=n);src=np.zeros(n,np.uint16);np.bitwise_or.at(src,ix,np.uint16(1)<<K.astype(np.uint16));numviews=np.array([int(x).bit_count() for x in src])
cnt2=np.bincount(ix,weights=(A>=2),minlength=n);keep=(numviews>=2)|(cnt2>=1)
# Average color and position within each retained voxel, rather than duplicate
# the same source patch many times; count captures separately from samples.
pos=np.stack([np.bincount(ix,weights=P[:,k],minlength=n)/count for k in range(3)],axis=1)
color=np.stack([np.bincount(ix,weights=C[:,k],minlength=n)/count for k in range(3)],axis=1)
pos=pos[keep];color=color[keep];views=numviews[keep]
dt,_=cKDTree(pos).query(pos,k=5);radius=np.clip(dt[:,4]*.53,.04,.15)
# Reject isolated noisy floaters (sparse strips don't justify a giant disc).
accepted=dt[:,4]<.33;pos=pos[accepted];color=color[accepted];radius=radius[accepted];views=views[accepted]
data=np.column_stack([pos,color,radius]).astype('<f4')
a.out.parent.mkdir(exist_ok=True,parents=True)
with gzip.open(a.out,'wb',compresslevel=7) as f:f.write(struct.pack('<I',len(data)));f.write(data.tobytes())
report={'source':'andreymaznyak / Mapillary 2026 CC BY-SA 4.0; fused static stereo surface samples','inputSamples':len(P),'voxelM':vsize,'surfels':len(data),'multiSourceVoxels':int((views>=2).sum()),'radiusRangeM':[float(radius.min()),float(radius.max())],'boundsXYZ':[pos.min(0).tolist(),pos.max(0).tolist()],'limits':'Color and position from cross-supported reconstructions; disc display extent estimated from local density. Not an optimized Gaussian radiance field or complete solid mesh. Held-out images not used.'}
a.report.write_text(json.dumps(report,indent=2)+'\n');print(report)

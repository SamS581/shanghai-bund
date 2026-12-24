"""Direct per-camera daylight photo meshes from calibrated training color,
prior shared skyline depth, and bounded same-silhouette completion. Keeps
native source pixels rather than resampling via a dusk camera intermediate.
All derived data are private, no owner raw photos/metadata published."""
import json,struct,cv2,numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt
from pathlib import Path
from PIL import Image
cv2.setNumThreads(1)
out=Path('day-skyline-backing-286-private');out.mkdir(exist_ok=True)
base=Path('day-native-248');extra=Path('owner-extra-day-277-private');m=json.load(open(base/'manifest.json'));O=np.array(m['worldOriginM']);views=[q for q in m['views'] if q['role']=='train']+json.load(open(extra/'manifest.json'))['views'];P=np.load(base/'old-day.npz')['means'];P=P[P[:,0]>200];rows=[]
for j,q in enumerate(views):
 root=extra if q['photoId'].startswith('owner-extra-') else base
 im=np.asarray(Image.open(root/'train/images'/q['name']).convert('RGB'));mask=np.asarray(Image.open(root/'train/masks'/(Path(q['name']).stem+'.png')).convert('L'))>128
 W,H=q['size'];NW=512;NH=int(round(H/W*NW));K=np.asarray(q['K']);R=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix();t=np.asarray(q['translation']);pc=P@R.T+t;dep=pc[:,2];xs=NW/W;ys=NH/H
 u=np.rint((pc[:,0]/np.maximum(dep,.1)*K[0,0]+K[0,2]+.5)*xs-.5).astype(int);v=np.rint((pc[:,1]/np.maximum(dep,.1)*K[1,1]+K[1,2]+.5)*ys-.5).astype(int)
 good=(dep>180)&(dep<2400)&(u>=0)&(u<NW)&(v>=0)&(v<NH);buf=np.full((NH,NW),np.inf,np.float32);np.minimum.at(buf,(v[good],u[good]),dep[good]);maskLo=cv2.resize(mask.astype(np.uint8),(NW,NH),interpolation=cv2.INTER_AREA)>0
 valid=np.isfinite(buf)&maskLo;dist,ix=distance_transform_edt(~valid,return_indices=True);near=buf[tuple(ix)]
 # Use only the learned depth support or bounded small source silhouette holes.
 # Depth disparity discontinuities are retained, not bridged.
 kept=maskLo&(dist<80)&np.isfinite(near);D=np.where(kept,near,0).astype(np.float32);D0=D.copy();median=cv2.medianBlur(D,5);smooth=kept&~valid&(median>0)&(np.abs(median-D)<.08*D);D[smooth]=median[smooth]
 Y,X=np.meshgrid(np.arange(0,NH,2),np.arange(0,NW,2),indexing='ij');d=D[Y,X];ray=np.stack([((X+.5)/xs-.5-K[0,2])/K[0,0],((Y+.5)/ys-.5-K[1,2])/K[1,1],np.ones_like(d)],-1);xyz=(ray*d[...,None]-t)@R;ids=np.arange(d.size).reshape(d.shape);tri=np.concatenate([np.stack([ids[:-1,:-1],ids[1:,:-1],ids[:-1,1:]],-1).reshape(-1,3),np.stack([ids[:-1,1:],ids[1:,:-1],ids[1:,1:]],-1).reshape(-1,3)]);ds=d.ravel()[tri];tri=tri[(ds>180).all(1)&(ds.max(1)-ds.min(1)<np.maximum(25,ds.mean(1)*.09))]
 if len(tri)<500:continue
 used=np.unique(tri);lut=np.full(d.size,-1,np.int32);lut[used]=np.arange(len(used));tri=lut[tri].astype('<u4');name=f'day-backing-{j:02d}';mesh=name+'.bin';depth=name+'-depth.png';color=name+'.webp'
 with open(out/mesh,'wb') as f:f.write(struct.pack('<II',len(used),tri.size));xyz.reshape(-1,3)[used].astype('<f4').tofile(f);tri.tofile(f)
 ZZ=np.rint(np.clip(D/2400,0,1)*65535).astype(np.uint16);pack=np.dstack([(ZZ>>8).astype(np.uint8),(ZZ&255).astype(np.uint8),np.clip(dist/3,0,20).astype(np.uint8),kept.astype(np.uint8)*255]);Image.fromarray(pack).save(out/depth,compress_level=4)
 alpha=mask&(cv2.resize(kept.astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0);rgba=np.dstack([np.where(alpha[...,None],im,0),np.uint8(alpha)*255]);Image.fromarray(rgba).save(out/color,quality=92,method=3)
 row={'id':name,'meshFile':mesh,'depthFile':depth,'colorFile':color,'cameraWorldM':q['cameraWorldM'],'rotationWorldToCamera':R.tolist(),'translationLocal':t.tolist(),'intrinsicsNormalized':[K[0,0]/W,K[1,1]/H,(K[0,2]+.5)/W,(K[1,2]+.5)/H],'priorDepthPixels':int(valid.sum()),'inferredDepthPixels':int((kept&~valid).sum()),'actualColorPixels':int(alpha.sum()),'triangles':len(tri),'provenance':q['provenance']};rows.append(row);print(j,row['priorDepthPixels'],row['actualColorPixels'],flush=True)
manifest={'id':'direct-day-backing','source':'Public Mapillary filipb CC BY-SA4.0; owner-authorized private photographs','origin':O.tolist(),'default':True,'minDepthM':180,'maxDepthM':2400,'maxSourceDistanceM':165,'photoDepthBias':.035,'sourceLighting':'day','headingAware':True,'sourceDistanceScale':95,'sources':rows,'limits':'Actual training-only source colors on extended nearest measured/inferred skyline depth. Explicit wide hole completion behind direct detail; not surveyed or measured new geometry.'};json.dump(manifest,open(out/'manifest.json','w'),indent=2)
rep={'views':len(rows),'publicViews':sum(q['provenance']=='public' for q in rows),'ownerViews':sum(q['provenance']=='owner' for q in rows),'actualColorPixels':sum(q['actualColorPixels'] for q in rows),'priorDepthPixels':sum(q['priorDepthPixels'] for q in rows),'inferredDepthPixels':sum(q['inferredDepthPixels'] for q in rows),'triangles':sum(q['triangles'] for q in rows),'limits':manifest['limits']};json.dump(rep,open(out/'report.json','w'),indent=2);print(rep,flush=True)

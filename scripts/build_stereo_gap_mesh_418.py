"""Fixed world-coordinate skyline surface completion from measured stereo only.
Triangulate connected, supported pixels, reject long depth tears, reserve
every fifth independent reference map for validation, and assign one reference
per 15m³ cell. Native public training photography stays source-aligned.
No fabricated unseen building backs or viewer-dependent source selection."""
import json,sys,numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
p=Path('quality-pilot-387');d=p/'dense-city-410';out=p/'stereo-gap-mesh-418';out.mkdir(exist_ok=True)
rows=json.load(open(d/'metrics.json'))['referenceViews'];ids=[r['id'] for r in rows]
poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'};assert set(ids)<=set(poses)
data={i:np.load(d/(i+'-east.npz')) for i in ids};reserved=[i for k,i in enumerate(ids) if k%5==2];fit=[i for i in ids if i not in reserved]
ref=np.concatenate([data[i]['world'][data[i]['valid']&(data[i]['agree']>=2)] for i in reserved]);tree=cKDTree(ref)
candidate={};votes={};step=15.
for i in fit:
 q=data[i];X=q['world'];H,W=X.shape[:2];valid=q['valid']&(q['agree']>=2);g=np.arange(H*W).reshape(H,W);v=X.reshape(-1,3);depth=q['depth'].reshape(-1);ag=q['agree'].reshape(-1)
 F=np.concatenate([np.stack([g[:-1,:-1],g[:-1,1:],g[1:,:-1]],-1).reshape(-1,3),np.stack([g[1:,:-1],g[:-1,1:],g[1:,1:]],-1).reshape(-1,3)])
 F=F[valid.ravel()[F].all(1)];P=v[F];center=P.mean(1);L=np.max(np.linalg.norm(P-P[:,[1,2,0]],axis=-1),axis=1);rangeM=depth[F].mean(1);norm=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]);area=np.linalg.norm(norm,axis=1);slope=np.abs(norm[:,1])/np.maximum(area,1e-8)
 ok=(L<np.maximum(8.,rangeM*.018))&(area>.05)&(slope<.88)&(center[:,1]>4.)
 F=F[ok];center=center[ok];rangeM=rangeM[ok];distance,_=tree.query(center,workers=2)
 accept=distance<np.maximum(8.,rangeM*.015);F=F[accept];center=center[accept];distance=distance[accept]
 if not len(F):continue
 keys=np.floor(center/step).astype(np.int32);u,inv=np.unique(keys,axis=0,return_inverse=True);s=ag[F].mean(1);quality=(1.+.12*np.minimum(s,8))/(1.+distance/14)
 score=np.bincount(inv,weights=quality)
 for j,key in enumerate(u):
  k=tuple(key.tolist());v0=votes.get(k,(0,None))
  if score[j]>v0[0]:votes[k]=(float(score[j]),i)
 candidate[i]=(F,keys,distance)
 print('candidate measured',i,len(F),flush=True)
# Direct source-native color at two times depth raster resolution, not an AI upscale.
W,H=768,384;Focal=560.;FRONT=np.array([1.,.075,0.],np.float32);FRONT/=np.linalg.norm(FRONT);RIGHT=np.array([0,0,1.],np.float32);UP=np.cross(RIGHT,FRONT)
xx,yy=np.meshgrid((np.arange(W*2,dtype=np.float32)+.5-W)/float(Focal*2),(np.arange(H*2,dtype=np.float32)+.5-H)/float(Focal*2));rays=FRONT+xx[...,None]*RIGHT-yy[...,None]*UP
rep=[]
for i,(tri,keys,dist) in candidate.items():
 keep=np.array([votes[tuple(k.tolist())][1]==i for k in keys]);tri=tri[keep]
 if not len(tri):continue
 X=data[i]['world'];u,iv=np.unique(tri,return_inverse=True);verts=X.reshape(-1,3)[u];uv=np.stack([((u%W)+.5)/W,1-((u//W)+.5)/H],-1).astype('f4')
 np.savez_compressed(out/(i+'-mesh.npz'),positions=verts,uv=uv,triangles=iv.reshape(-1,3))
 rgb=np.asarray(Image.open('full-originals/'+i+'.jpg').convert('RGB'));R=np.array(poses[i]['rotationCameraToWorld'],np.float32);q=rays@R;norm=np.linalg.norm(q,axis=-1)
 U=np.float32((np.arctan2(q[...,0],-q[...,2])%(2*np.pi))*rgb.shape[1]/(2*np.pi)-.5);V=np.float32((.5-np.arcsin(np.clip(q[...,1]/norm,-1,1))/np.pi)*rgb.shape[0]-.5)
 im=cv2.remap(rgb,U,V,cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP);Image.fromarray(im).save(out/(i+'-texture.jpg'),quality=95,subsampling=0)
 rep.append({'sourceId':i,'vertices':len(verts),'triangles':len(tri),'reservedDepthMedianDistanceM':float(np.median(dist[keep]))})
total=sum(x['triangles'] for x in rep);report={'source':'andreymaznyak / Mapillary CC BY-SA4.0','fitReferenceMaps':len(fit),'reservedReferenceMaps':len(reserved),'selectedReferenceMaps':len(rep),'reservedPoints':len(ref),'selectedCells':len(votes),'candidateTriangles':total,'sources':rep,'limits':'Distant measured front surfaces only; reserved reference depth consistency not independent held-out image quality. World depth uncertainty and gaps remain. Separate model clipping follows.'};(out/'report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)

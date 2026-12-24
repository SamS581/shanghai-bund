"""Native longitudinal far-city texture projections; frozen training views only.
Existing depth priors used on static distant objects with explicit completion."""
import json, cv2,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
cv2.setNumThreads(2)
out=Path('quality-pilot-387/longitudinal');out.mkdir(exist_ok=True);root=Path('release382/Full-scene');m=json.load(open(root/'scene-manifest.json'));poses={x['id']:x for x in json.load(open('capture/poses.json'))['poses']}
W,H=1536,1024;Y,X=np.mgrid[:H,:W].astype('f4')
for rec in m['longitudinalPhoto']:
 s=rec['sources'][1];key=rec['id'];sid=s['id'].split('-')[0];pose=poses[sid];assert pose['role']=='train'
 K=np.array(s['intrinsicsNormalized']);R=np.array(s['rotationWorldToCamera']);C=np.array(s['cameraWorldM']);ray=np.stack([((X+.5)/W-K[2])/K[0],((Y+.5)/H-K[3])/K[1],np.ones_like(X)],-1)@R;ray=ray@np.asarray(pose['rotationCameraToWorld']);I=np.asarray(Image.open('full-originals/'+sid+'.jpg').convert('RGB'));labels=np.asarray(Image.open('capture/train/'+sid+'-labels.png'))
 def remap(A,mode):
  h,w=A.shape[:2];norm=np.linalg.norm(ray,axis=-1);u=((np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype('f4');v=((.5-np.arcsin(np.clip(ray[...,1]/norm,-1,1))/np.pi)*h-.5).astype('f4');return cv2.remap(A,u,v,mode,borderMode=cv2.BORDER_WRAP)
 rgb=remap(I,cv2.INTER_CUBIC);lab=remap(labels,cv2.INTER_NEAREST)
 Image.fromarray(rgb).save(out/(key+'-native.jpg'),quality=92)
 np.savez_compressed(out/(key+'-raw.npz'),rgb=rgb,lab=lab)
# Build each far-only surface on a dense camera-depth grid. The upper skyline
# boundary is derived from the native training picture (not an evaluation view).
for rec in m['longitudinalPhoto']:
 s=rec['sources'][1];key=rec['id'];raw=np.load(out/(key+'-raw.npz'));rgb=raw['rgb'];lab=raw['lab']
 Q=np.asarray(Image.open(root/s['depthFile']).convert('RGBA'));h,w=Q.shape[:2];D=(Q[...,0].astype('f4')*256+Q[...,1])*rec['maxDepthM']/65535.;prior=(Q[...,3]>128)&(D>100)
 a=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA).astype('f4');b=cv2.resize(lab,(w,h),interpolation=cv2.INTER_NEAREST);yy,xx=np.mgrid[:h,:w].astype('f4');xr=xx/(w-1);yr=yy/(h-1)
 # Robust linear row sky fit from semantic sky samples above horizon.
 coeff=np.full((h,2,3),np.nan,'f4')
 for j in range(h):
  sl=slice(max(0,j-2),min(h,j+3));iy,ix=np.where((b[sl]==10));iy+=max(0,j-2)
  if len(ix)<30:continue
  F=np.column_stack([np.ones(len(ix)),xr[iy,ix]]);C=a[iy,ix];good=np.ones(len(ix),bool)
  for _ in range(2):
   q=np.linalg.lstsq(F[good],C[good],rcond=None)[0];err=np.max(abs(F@q-C),axis=1);good=err<max(5,np.percentile(err,90))
  coeff[j]=q
 for i in range(2):
  for c in range(3):
   z=coeff[:,i,c];good=np.isfinite(z);z[:]=np.interp(np.arange(h),np.where(good)[0],z[good]);z[:]=cv2.GaussianBlur(z[:,None],(1,9),0).ravel()
 sky=coeff[:,0,None,:]+coeff[:,1,None,:]*xr[...,None];err=np.max(abs(a-sky),axis=-1)
 if key=='north':
  region=(xr>.26)&(yr<.643)&(yr>.24);region&=~((xr>.80)&(xr<.855)&(yr>.55))
 else:
  border=np.interp(xr[0],[0,.20,.35,.50,.65,1],[.65,.65,.60,.50,.45,.40])[None,:]
  region=(yr<border)&(yr>.08)&(xr<.61)
 near=cv2.dilate(prior.astype('u1'),np.ones((19,19),'u1'))>0
 valid=region&near&((err>15)|(prior&(err>9)))
 valid=cv2.morphologyEx(valid.astype('u1'),cv2.MORPH_CLOSE,np.ones((3,3),'u1'))>0
 n,L,stats,_=cv2.connectedComponentsWithStats(valid.astype('u1'),8);keep=stats[:,cv2.CC_STAT_AREA]>12;keep[0]=False;valid=keep[L]
 dist,idx=distance_transform_edt(~prior,return_indices=True);dep=D[tuple(idx)];ok=cv2.dilate(valid.astype('u1'),np.ones((3,3),'u1'))>0;dep=np.where(ok,dep,0)
 K=np.array(s['intrinsicsNormalized']);R=np.array(s['rotationWorldToCamera']);C=np.array(s['cameraWorldM']);grid=np.stack([((xx+.5)/w-K[2])/K[0],((yy+.5)/h-K[3])/K[1],np.ones_like(xx)],-1)@R;p=C+grid*dep[...,None]
 ids=np.arange(h*w).reshape(h,w);F=np.concatenate((np.stack([ids[:-1,:-1],ids[1:,:-1],ids[:-1,1:]],-1).reshape(-1,3),np.stack([ids[:-1,1:],ids[1:,:-1],ids[1:,1:]],-1).reshape(-1,3)));ds=dep.ravel()[F];F=F[ds.min(1)>100]
 used=np.unique(F);lut=np.full(h*w,-1,'i4');lut[used]=np.arange(len(used));uv=np.stack([(xx+.5)/w,1-(yy+.5)/h],-1).reshape(-1,2)[used]
 np.savez_compressed(out/(key+'-mesh.npz'),positions=p.reshape(-1,3)[used].astype('f4'),triangles=lut[F].astype('i4'),uv=uv.astype('f4'))
 alpha=cv2.resize(valid.astype('u1')*255,(W,H),interpolation=cv2.INTER_LINEAR);Image.fromarray(np.dstack([rgb,alpha])).save(out/(key+'-color.png'))
 result={'heading':key,'sourceId':s['id'],'source':'Mapillary andreymaznyak CC BY-SA4.0','nativeTexture':[W,H],'triangles':len(F),'pixelsWithPrior':int((prior&valid).sum()),'pixelsWithCompletion':int((~prior&valid).sum()),'limits':'Training-image silhouette constrained to existing inferred and measured depth prior; completed depths and stitching are inferred, not surveyed architecture.'};(out/(key+'-report.json')).write_text(json.dumps(result,indent=2));print(result)

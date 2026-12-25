"""Robust training-photo sky subtraction for five dusk sources. Avoid
provider semantic mask holes, preserve recognizable towers and real apertures
while excluding near lamps and water. All source-camera data unchanged."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
cv2.setNumThreads(2);p=Path('quality-pilot-387/south-city-sources-466');cfg=json.load(open(p/'manifest.json'));poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']}
for s in cfg['sources']:
 if not s['key'].startswith('south-city-'):continue
 fn=Path(s['sourceFile']);I=np.asarray(Image.open(fn).convert('RGBA'));N=I.shape[0];n=960;a=cv2.resize(I[:,:,:3],(n,n),interpolation=cv2.INTER_AREA).astype('f4');yy,xx=np.mgrid[:n,:n].astype('f4');xn=(xx+.5)/n*2-1
 K=np.asarray(s['intrinsicsNormalized']);R=np.asarray(s['rotationWorldToCamera']);q=poses[s['photoId']];ray=np.stack([((xx+.5)/n-K[2])/K[0],((yy+.5)/n-K[3])/K[1],np.ones_like(xx)],-1)@R;local=ray@np.asarray(q['rotationCameraToWorld']);norm=np.linalg.norm(local,axis=-1);u=(np.arctan2(local[...,0],-local[...,2])%(2*np.pi))/(2*np.pi);v=.5-np.arcsin(np.clip(local[...,1]/norm,-1,1))/np.pi
 L=np.asarray(Image.open(Path('capture/train',s['photoId']+'-labels.png')));lab=cv2.remap(L,(u*L.shape[1]-.5).astype('f4'),(v*L.shape[0]-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 # Use all pixels well above skyline, and reliable sky-labelled rows, with
 # robust row-local fit. Sky color comes from the same source photo.
 known=((lab==10)&(yy<n*.57))|(yy<n*.20)
 known=cv2.erode(known.astype('u1'),np.ones((5,5),'u1'))>0;coeff=np.full((n,2,3),np.nan,'f4')
 for j in range(n):
  lo=max(0,j-2);hi=min(n,j+3);y0,x0=np.where(known[lo:hi]);y0+=lo
  if len(x0)<30:continue
  A=np.stack([np.ones(len(x0)),xn[y0,x0]],-1);C=a[y0,x0];good=np.ones(len(C),bool)
  for _ in range(3):
   B=np.linalg.lstsq(A[good],C[good],rcond=None)[0];err=np.max(abs(A@B-C),axis=1);good=err<max(4,np.percentile(err,88))
   if good.sum()<20:break
  coeff[j]=B
 for j in range(2):
  for c in range(3):
   v0=coeff[:,j,c];good=np.isfinite(v0);v0[:]=np.interp(np.arange(n),np.where(good)[0],v0[good]);v0[:]=cv2.GaussianBlur(v0[:,None],(1,11),0).ravel()
 sky=coeff[:,0,None,:]+coeff[:,1,None,:]*xn[...,None];err=np.max(abs(a-sky),axis=-1)
 slope=ray[...,1]/np.linalg.norm(ray[...,[0,2]],axis=-1)
 candidate=(yy>n*.23)&(yy<n*.61)&(slope>-.036)&(slope<.72)
 reject=np.isin(lab,[0,1,5,6,7,11,12,13,14,15,16,17,18]);semantic=np.isin(lab,[2,3]);mask=candidate&~reject&((err>23)|((err>12)&semantic))
 mask=cv2.morphologyEx(mask.astype('u1'),cv2.MORPH_CLOSE,np.ones((3,3),'u1'))>0
 k,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype('u1'),8);keep=stats[:,cv2.CC_STAT_AREA]>12;keep[0]=False;mask=keep[labels]
 a0=cv2.resize(mask.astype('u1')*255,(N,N),interpolation=cv2.INTER_LINEAR);Image.fromarray(np.dstack([I[:,:,:3],a0])).save(fn,compress_level=4)
 s['oldBuildingPixels']=s['actualBuildingPixels'];s['actualBuildingPixels']=int((a0>127).sum());s['maskLimits']='Source sky color subtraction plus semantic mask rejection; true silhouette approximate. Depth and object ID gate applied independently.';print(s['key'],s['oldBuildingPixels'],s['actualBuildingPixels'],flush=True)
(p/'manifest.json').write_text(json.dumps(cfg,indent=2))

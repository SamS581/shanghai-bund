"""Original-resolution, privacy-blurred static paving detail. Rectify square
patches from training-only near-vertical views; retain only material-scale
high frequencies, not route geometry or moving-object pixels."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
cv2.setNumThreads(1)
out=Path('measured-granite-261');out.mkdir(exist_ok=True)
r=json.load(open('bund-progress/data/reconstruction/mapillary-route-490.json'));poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];C=np.asarray([q['pose']['cameraLocalM'] for q in r['views']]);C=C[np.argsort(C[:,2])]
def center(z):return np.interp(z,C[:,2],C[:,0])
def ground(x,z):
 a,b,c=r['ground']['planeYXZ'];y=a*x+b*z+c
 for band in r['ground'].get('planeBands',[]):
  a,b,c=band['planeYXZ'];l,h=band['blendZ'];t=np.clip((z-l)/(h-l),0,1);w=t*t*(3-2*t);y=y*(1-w)+(a*x+b*z+c)*w
 return y
def project(a,w,h):
 d=np.linalg.norm(a,axis=-1);return ((np.arctan2(a[...,0],-a[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(a[...,1]/np.maximum(d,1e-8),-1,1))/np.pi)*h-.5).astype(np.float32)
# 0.6m square inside a paving slab. Search actual unoccluded stone in the
# closest three metres, avoid grout lines for a clean repeating material.
size=.60;S=768;grid=np.meshgrid((np.arange(48)+.5)*size/48-size/2,(np.arange(48)+.5)*size/48-size/2);samples=[];records=[]
for j in np.rint(np.linspace(0,len(poses)-1,22)).astype(int):
 q=poses[j];c=np.asarray(q['cameraLocalM']);Q=np.asarray(q['rotationCameraToWorld']);lab=np.asarray(Image.open(Path('capture/train')/(q['id']+'-labels.png')));h,w=lab.shape;rgb=np.asarray(Image.open(Path('full-originals')/(q['id']+'.jpg')).convert('RGB'),np.float32)/255;H,W=rgb.shape[:2];best=None
 for dx in [-1.7,-1.1,-.5,.4,1,1.6]:
  for dz in [-2.3,-1.7,-1,-.3,.4,1.1,1.8,2.4]:
   x=c[0]+dx+grid[0];z=c[2]+dz+grid[1];P=np.stack([x,ground(x,z),z],-1);ray=(P-c)@Q;u,v=project(ray,w,h);l=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);valid=np.isin(l,[0,1,9])
   if valid.mean()<.998:continue
   u,v=project(ray,W,H);im=cv2.remap(rgb,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);lum=im.mean(-1);lc=lum-cv2.GaussianBlur(lum,(0,0),4);grad=np.abs(cv2.Sobel(lum,cv2.CV_32F,1,0))+np.abs(cv2.Sobel(lum,cv2.CV_32F,0,1))
   if lum.mean()<.24 or lum.mean()>.7 or (im.max(-1)-im.min(-1)).mean()>.20:continue
   # Avoid strong joint/shadow edge patches; prefer authentic fine grain.
   score=float(np.quantile(grad,.98)*.75 + np.std(cv2.GaussianBlur(lum,(0,0),4))*2 - np.std(lc)*.2)
   if best is None or score<best[0]:best=(score,dx,dz)
 if best is None:continue
 score,dx,dz=best;x,z=np.meshgrid(c[0]+dx+(np.arange(S)+.5)*size/S-size/2,c[2]+dz+(np.arange(S)+.5)*size/S-size/2);P=np.stack([x,ground(x,z),z],-1);u,v=project((P-c)@Q,W,H);patch=cv2.remap(rgb,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);lum=patch.mean(-1);res=lum-cv2.GaussianBlur(lum,(0,0),40);res=np.clip(res,-.095,.095);res-=res.mean()
 samples.append(res);records.append({'photoId':q['id'],'score':score,'std':float(res.std())});print(records[-1],flush=True)
assert len(samples)>=3
# Tile 4 material patches smoothly; preserve no identifiable scene content.
order=np.argsort([q['score'] for q in records]);tiles=[samples[k] for k in order[:4]]
out0=np.zeros((S,S),np.float32);ws=np.zeros_like(out0);half=S//2;ww=np.hanning(half*2);window=np.outer(ww,ww).astype(np.float32)
for i,t in enumerate(tiles):
 a=np.roll(np.roll(t,(i//2)*half,0),(i%2)*half,1);w0=np.roll(np.roll(window,(i//2)*half,0),(i%2)*half,1);out0+=a*w0;ws+=w0
out0/=np.maximum(ws,.001);# periodic blend edges with their opposing samples
edge=24
for i in range(edge):
 u=(edge-i)/(2*edge);r0=out0[i,:].copy();r1=out0[-i-1,:].copy();out0[i]=(1-u)*r0+u*r1;out0[-i-1]=(1-u)*r1+u*r0
 c0=out0[:,i].copy();c1=out0[:,-i-1].copy();out0[:,i]=(1-u)*c0+u*c1;out0[:,-i-1]=(1-u)*c1+u*c0
out0-=out0.mean();enc=np.uint8(np.clip(.5+out0*5,0,1)*255+.5);Image.fromarray(enc).save(out/'measured-granite-grain.png',compress_level=4)
rep={'source':'andreymaznyak / Mapillary CC BY-SA 4.0; original-resolution training-only pavement patches','trainingPatches':len(samples),'chosen': [records[k] for k in order[:4]],'textureScaleM':size,'textureEncoding':'0.5 + 5 * signed observed luminance residual','residualStd':float(out0.std()),'limits':'Actual material detail only; repeated surface texture, not measured paving joint locations. Heldout panoramas excluded.'};json.dump(rep,open(out/'report.json','w'),indent=2);print(rep,flush=True)

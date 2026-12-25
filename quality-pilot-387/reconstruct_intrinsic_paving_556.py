"""Native training-only detail reconstruction. Removes low-frequency lighting
per source and rejects inconsistent moving-shadow edges using multi-view support.
This reconstructs relative reflectance detail, not absolute albedo or lighting.
"""
import json,sys,warnings
import numpy as np,cv2
from pathlib import Path
from PIL import Image
cv2.setNumThreads(1)
p=Path('quality-pilot-387');tile=sys.argv[1];zc=float(sys.argv[2]);out=p/f'intrinsic-paving-556-{tile}';out.mkdir(exist_ok=True)
m=json.load(open('release382/Full-scene/scene-manifest.json'));spec=next(t for t in m['coherentPavement']['tiles'] if t['tile']==tile);g=m['pavement'];poses=json.load(open('capture/poses.json'))['poses'];route=np.asarray(m['splat']['routePointsM']);route=route[np.argsort(route[:,2])]
tex=.015;ox,oz,ox1,oz1=spec['boundsXZ'];z0=max(oz,zc-10);z1=min(oz1,zc+10);ztest=np.linspace(z0,z1,100);cx=np.interp(ztest,route[:,2],route[:,0]);x0=max(ox,np.floor((cx.min()-4.6)/tex)*tex);x1=min(ox1,np.ceil((cx.max()+4.6)/tex)*tex);nx,nz=round((x1-x0)/tex),round((z1-z0)/tex);x1=x0+nx*tex;z1=z0+nz*tex
xs=x0+(np.arange(nx,dtype='f4')+.5)*tex;zs=z0+(np.arange(nz,dtype='f4')+.5)*tex;X,Z=np.meshgrid(xs,zs)
def ground(x,z):
 a,b,c=g['planeYXZ'];y=a*x+b*z+c
 for q in g['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];v=np.clip((z-lo)/(hi-lo),0,1);t=v*v*(3-2*v);y=y*(1-t)+(a*x+b*z+c)*t
 return y
P=np.stack([X,ground(X,Z),Z],-1).astype('f4');corridor=np.abs(X-np.interp(Z,route[:,2],route[:,0]))<4.6
def project(r,w,h):
 n=np.linalg.norm(r,axis=-1);return ((np.arctan2(r[...,0],-r[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype('f4'),((.5-np.arcsin(np.clip(r[...,1]/n,-1,1))/np.pi)*h-.5).astype('f4')
S=[]
sift=cv2.SIFT_create(nfeatures=3500,contrastThreshold=.012);matcher=cv2.BFMatcher()
for q in sorted(poses,key=lambda q:q['cameraLocalM'][2]):
 if q['role']!='train' or not z0-12<q['cameraLocalM'][2]<z1+12:continue
 C=np.asarray(q['cameraLocalM'],'f4');delta=P-C;dist=np.linalg.norm(delta,axis=-1);inc=np.maximum(0,-delta[...,1]/np.maximum(dist,1.e-5));r=delta@np.asarray(q['rotationCameraToWorld'],'f4')
 lab=np.asarray(Image.open(Path('capture/train')/(q['id']+'-labels.png')));lu,lv=project(r,lab.shape[1],lab.shape[0]);lbl=cv2.remap(lab,lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dy=cv2.remap(cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((9,9),'u1')),lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);valid=np.isin(lbl,[0,1])&(dy==0)&(dist<12)&(inc>.22)&corridor
 if valid.sum()<5000:continue
 I=np.asarray(Image.open(Path('native-route-train')/(q['id']+'.jpg')).convert('RGB'));u,v=project(r,I.shape[1],I.shape[0]);rgb=cv2.remap(I,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 # Convert gamma-encoded luminance to linear, then normalized masked
 # Gaussian at 20cm. Suppress broad illumination and moving shadows.
 y=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f4')/255.;Y=np.where(y<.04045,y/12.92,((y+.055)/1.055)**2.4);log=np.log(np.maximum(Y,.015));val=valid.astype('f4');sigma=.20/tex;den=cv2.GaussianBlur(val,(0,0),sigma);blur=cv2.GaussianBlur(log*val,(0,0),sigma)/np.maximum(den,1.e-5)
 detail=np.clip(log-blur,-.65,.65);valid &= den>.82;weight=np.where(valid,inc**2/(dist**2+1),0).astype('f4')
 # grayscale detail features, downsample at 3cm
 im=np.uint8(np.clip((detail*.6+.5)*255,0,255));im=cv2.resize(im,(nx//2,nz//2),interpolation=cv2.INTER_AREA);ms=cv2.resize(np.uint8(valid)*255,(nx//2,nz//2),interpolation=cv2.INTER_NEAREST);kp,de=sift.detectAndCompute(im,ms)
 S.append({'z':float(C[2]),'detail':detail,'weight':weight,'kp':kp,'de':de,'valid':int(valid.sum())});print('projected',round(float(C[2]),2),int(valid.sum()),len(kp),flush=True)
anchor=max(S,key=lambda q:float(q['weight'].sum()));W=np.zeros((nz,nx,5),'f4');D=np.zeros((nz,nx,5),'f4');rows=[]
for q in S:
 aff=None;inliers=0
 if q is not anchor and q['de'] is not None and anchor['de'] is not None:
  pairs=matcher.knnMatch(q['de'],anchor['de'],k=2);good=[k for x in pairs if len(x)==2 for k,l in [x] if k.distance<.73*l.distance]
  if len(good)>=15:
   a=np.float32([q['kp'][k.queryIdx].pt for k in good]);b=np.float32([anchor['kp'][k.trainIdx].pt for k in good]);M,inl=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=1.5,maxIters=2500,confidence=.995)
   if M is not None:
    inliers=int(inl.sum());scale=np.linalg.norm(M[0,:2]);rot=np.degrees(np.arctan2(M[1,0],M[0,0]));ctr=np.array([nx/4,nz/4]);shift=np.linalg.norm(M[:,:2]@ctr+M[:,2]-ctr)*tex*2
    if inliers>=18 and .994<scale<1.006 and abs(rot)<.6 and shift<.16:aff=M.copy();aff[:,2]*=2
 d=q['detail'];w=q['weight']
 if aff is not None:d=cv2.warpAffine(d,aff,(nx,nz),flags=cv2.INTER_LINEAR);w=cv2.warpAffine(w,aff,(nx,nz),flags=cv2.INTER_NEAREST)
 w=np.where(corridor,w,0);slot=W.argmin(-1);rr,cc=np.indices(slot.shape);take=w>W[rr,cc,slot];i,j=rr[take],cc[take];k=slot[take];W[i,j,k]=w[take];D[i,j,k]=d[take];rows.append({'trainZ':q['z'],'validTexels':q['valid'],'alignmentAccepted':aff is not None,'inliers':inliers})
R=np.zeros((nz,nx,4),'u1');support=0;strong=0
for i in range(0,nz,96):
 w=W[i:i+96];d=D[i:i+96];valid=w>0
 with warnings.catch_warnings():warnings.simplefilter('ignore');med=np.nanmedian(np.where(valid,d,np.nan),axis=2)
 med=np.nan_to_num(med);agree=valid&(abs(d-med[:,:,None])<.15);n=agree.sum(-1);aw=w*agree;fused=(d*aw).sum(-1)/np.maximum(aw.sum(-1),1.e-9)
 mask=n>=3;# require persistent sign for strong detail. Single-source shadow edges rejected.
 sign=(np.sign(d)==np.sign(fused[:,:,None]))&agree;consistent=(sign.sum(-1)>=3)|(abs(fused)<.08);mask&=consistent
 # Store linear multiplier as non-color RGB, neutral 0.5 = 1.0.
 gain=np.clip(np.exp(fused*1.2),.60,1.42);R[i:i+96,:,:3]=np.uint8(np.repeat((gain*.5*255+.5)[:,:,None],3,axis=2));R[i:i+96,:,3]=np.uint8(mask)*255;support+=int(mask.sum());strong+=int((mask&(abs(fused)>.10)).sum())
Image.fromarray(R).save(out/'intrinsic-detail.png',compress_level=3)
rep={'tile':tile,'station':zc,'boundsXZ':[x0,z0,x1,z1],'texelM':tex,'dimensions':[nx,nz],'trainingViews':len(S),'alignmentsAccepted':sum(r['alignmentAccepted'] for r in rows),'corroboratedAreaM2':support*tex*tex,'strongPersistentDetailAreaM2':strong*tex*tex,'sourceDiagnostics':rows,'limits':'Relative high-pass reflectance detail only; strong illumination changes rejected by multi-view agreement and local normalization; no absolute albedo and no gap fill. Holdout test still required.'};(out/'report.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='sourceDiagnostics'})

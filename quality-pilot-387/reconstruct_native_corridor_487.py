"""15 mm native-photo pavement corridor tile on blended fitted ground.
Reproject actual training photos, align small ortho residuals on stable
paving features, preserve a sharp corroborated source rather than blur
unaligned fine texture. No heldout pixels enter texture or alignment."""
import json,warnings
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
cv2.setNumThreads(1)
import sys
tile=sys.argv[1] if len(sys.argv)>1 else 'tile-09';out=Path('corridor-paving-487-'+tile);out.mkdir(exist_ok=True);root=Path('release382/Full-scene');m=json.load(open(root/'scene-manifest.json'));spec=next(t for t in m['coherentPavement']['tiles'] if t['tile']==tile);g=m['pavement'];old=np.array(Image.open(root/spec['file']).convert('RGBA'));ox,oz,ox1,oz1=spec['boundsXZ'];ot=spec['texelM'];poses=json.load(open('capture/poses.json'))['poses'];route=np.asarray(m['splat']['routePointsM']);route=route[np.argsort(route[:,2])];
tex=.015;z0,z1=oz,oz1;zc=np.linspace(z0,z1,100);cx=np.interp(zc,route[:,2],route[:,0]);x0=max(ox,np.floor((cx.min()-4.5)/tex)*tex);x1=min(ox1,np.ceil((cx.max()+4.5)/tex)*tex);nx,nz=round((x1-x0)/tex),round((z1-z0)/tex);x1=x0+nx*tex;z1=z0+nz*tex;xs=x0+(np.arange(nx,dtype='f4')+.5)*tex;zs=z0+(np.arange(nz,dtype='f4')+.5)*tex;X,Z=np.meshgrid(xs,zs)
def ground(x,z):
 a,b,c=g['planeYXZ'];y=a*x+b*z+c
 for q in g['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
P=np.stack([X,ground(X,Z),Z],-1).astype('f4')
ou=((X-ox)/ot-.5).astype('f4');ov=((Z-oz)/ot-.5).astype('f4');prior=cv2.remap(old,ou,ov,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);oldMask=(prior[...,3]>250)&(abs(X-np.interp(Z,route[:,2],route[:,0]))<4.5)
def project(r,w,h):
 n=np.linalg.norm(r,axis=-1);return ((np.arctan2(r[...,0],-r[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype('f4'),((.5-np.arcsin(np.clip(r[...,1]/n,-1,1))/np.pi)*h-.5).astype('f4')
sources=[];rows=[];sift=cv2.SIFT_create(nfeatures=3500,contrastThreshold=.015)
def kpdesc(rgb,mask):
 im=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(nx//2,nz//2),interpolation=cv2.INTER_AREA);ms=cv2.resize(np.uint8(mask)*255,(nx//2,nz//2),interpolation=cv2.INTER_NEAREST);return sift.detectAndCompute(im,ms)
for q in sorted(poses,key=lambda p:p['cameraLocalM'][2]):
 if q['role']!='train' or not z0-11<q['cameraLocalM'][2]<z1+11:continue
 C=np.array(q['cameraLocalM'],'f4');delta=P-C;dist=np.linalg.norm(delta,axis=-1);inc=np.maximum(0,-delta[...,1]/np.maximum(dist,1.e-5));r=delta@np.array(q['rotationCameraToWorld'],'f4')
 lab=np.array(Image.open(Path('capture/train')/(q['id']+'-labels.png')));lu,lv=project(r,lab.shape[1],lab.shape[0]);lbl=cv2.remap(lab,lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dy=cv2.remap(cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((5,5),'u1')),lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);valid=np.isin(lbl,[0,1])&(dy==0)&(dist<13.5)&(inc>.18)&oldMask
 if valid.sum()<3000:continue
 with Image.open('full-originals/'+q['id']+'.jpg') as im:I=np.array(im.convert('RGB'))
 u,v=project(r,I.shape[1],I.shape[0]);rgb=cv2.remap(I,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);weight=np.where(valid,inc**2/(dist**2+1),0).astype('f4');kp,de=kpdesc(rgb,valid)
 sources.append({'id':q['id'],'z':float(C[2]),'rgb':rgb,'weight':weight,'key':kp,'desc':de,'valid':int(valid.sum())});print('source',round(float(C[2]),2),int(valid.sum()),len(kp),flush=True)
anchor=max(sources,key=lambda q:float(q['weight'].sum()));matcher=cv2.BFMatcher();W=np.zeros((nz,nx,4),'f4');color=np.zeros((nz,nx,4,3),'u1')
for q in sources:
 affine=None;inliers=0;med=None
 if q is not anchor and q['desc'] is not None and anchor['desc'] is not None:
  pairs=matcher.knnMatch(q['desc'],anchor['desc'],k=2);good=[x for p in pairs if len(p)==2 for x,y in [p] if x.distance<.75*y.distance]
  if len(good)>=15:
   src=np.array([q['key'][x.queryIdx].pt for x in good],'f4');dst=np.array([anchor['key'][x.trainIdx].pt for x in good],'f4');M,inl=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=1.5,maxIters=2500,confidence=.995)
   if M is not None:
    inliers=int(inl.sum());scale=np.linalg.norm(M[0,:2]);angle=np.degrees(np.arctan2(M[1,0],M[0,0]));center=np.array([nx/4,nz/4]);shift=np.linalg.norm(M[:,:2]@center+M[:,2]-center)*2*tex;err=np.linalg.norm(src@M[:,:2].T+M[:,2]-dst,axis=1);med=float(np.median(err[inl.ravel()>0]))*2*tex
    if inliers>=18 and .994<scale<1.006 and abs(angle)<.6 and shift<.18:
     affine=M.copy();affine[:,2]*=2
 rgb=q['rgb'];ww=q['weight']
 if affine is not None:
  rgb=cv2.warpAffine(rgb,affine,(nx,nz),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);ww=cv2.warpAffine(ww,affine,(nx,nz),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
 ww=np.where(oldMask,ww,0);slot=W.argmin(-1);rr,cc=np.indices(slot.shape);take=ww>W[rr,cc,slot];i,j=rr[take],cc[take];k=slot[take];W[i,j,k]=ww[take];color[i,j,k]=rgb[take]
 rows.append({'trainZ':q['z'],'validTexels':q['valid'],'anchor':q is anchor,'alignmentAccepted':affine is not None,'inliers':inliers,'medianInlierM':med,'affine':None if affine is None else affine.tolist()});print('align',q['z'],inliers,med,affine is not None,flush=True)
# Corroboration required. Keep sharpest actual RGB subject to agreement,
# and compare mean-fused vs mostly nearest sharp source before selection.
fused=np.zeros((nz,nx,4),'u1');sharp=fused.copy()
for i in range(0,nz,96):
 ww=W[i:i+96];rgb=color[i:i+96].astype('f4');valid=ww>0;rgb=np.where(valid[...,None],rgb,np.nan)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(rgb,axis=2)
 agree=valid&(np.abs(rgb-med[:,:,None,:]).mean(-1)<18);n=agree.sum(-1);weight=ww*agree;avg=np.nansum(rgb*weight[...,None],axis=2)/np.maximum(weight.sum(-1)[...,None],1.e-8);ix=weight.argmax(-1);ii,jj=np.indices(ix.shape);best=np.nan_to_num(rgb[ii,jj,ix]);mask=(n>=2);fused[i:i+96,:,:3]=np.uint8(np.clip(avg+.5,0,255));sharp[i:i+96,:,:3]=np.uint8(np.clip(.25*avg+.75*best+.5,0,255));fused[i:i+96,:,3]=sharp[i:i+96,:,3]=np.uint8(mask)*255
# Both textures are genuine training-only actual pixels. Freeze test before
# comparing variants; sharp choice is not applied automatically.
Image.fromarray(fused).save(out/'paving-15mm-consensus.png',compress_level=3);Image.fromarray(sharp).save(out/'paving-15mm-sharp.png',compress_level=3)
rep={'tile':tile,'segment':'corridor','ground':'blended actual fitted planes','boundsXZ':[x0,z0,x1,z1],'texelM':tex,'dimensions':[nx,nz],'trainViews':len(sources),'alignedViews':sum(q['alignmentAccepted'] for q in rows),'observedAreaM2':float((fused[...,3]>0).sum()*tex*tex),'sourceDiagnostics':rows,'limits':'Fixed blended measured planes and previous observed footprint; bounded walking corridor; top four original-photo projections and color agreement >=2. Small training-only ortho affine corrections accepted only under tight bounds. No missing ground invented. Independent appearance QA still required.'};(out/'report.json').write_text(json.dumps(rep,indent=2));print(rep)

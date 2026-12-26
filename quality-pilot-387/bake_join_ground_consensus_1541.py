"""Source-consistent dusk pavement atlas on the validated 1527 plane
at the actual old/new Bund join. Only predeclared 24 training panoramas;
semantic ground/dynamic masks, independent depth consistency and
three-view photometric agreement. Transparent missing cells."""
from pathlib import Path
import json,cv2,numpy as np,time,warnings
from functools import lru_cache
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'west-join-ground-atlas-1541';D.mkdir(exist_ok=True)
a=json.load(open(P/'west-join-ground-1527/join-ground-1527-public.json'));base=np.array(a['baseXZ']);plane=np.array(a['planeABC']);cam=json.load(open(P/'west-join-feature-refine-1513/camera-list-1513-private.json'));z=np.load(P/'west-join-depth-1522/sweep-cross-supported-private.npz');C=z['C'].astype('f4');R=z['R'].astype('f4');DEP=z['depth'];HD,WD=DEP.shape[1:];path=C[:,[0,2]]
files={f.stem:f for fo in(P/'original-panoramas-1497',P/'original-panoramas-1504')for f in fo.glob('*.jpg')}
masks=[];labels=[];cv2.setNumThreads(2)
for i in range(len(cam)):
 m=cv2.imread(str(P/'west-join-masks-1519'/f'camera-{i:02d}-static.png'),0);l=cv2.imread(str(P/'west-join-masks-1519'/f'camera-{i:02d}-labels.png'),0);assert m is not None and l is not None;labels.append(l);masks.append((m>0)&(l<2))
masks=np.asarray(masks);MH,MW=masks.shape[1:]
@lru_cache(maxsize=10)
def img(i):
 q=cam[i];id=q['id'];f=Path('native-route-train')/(id+'.jpg')if q['old']else files[id];im=cv2.imread(str(f),cv2.IMREAD_REDUCED_COLOR_4);assert im is not None;return im
def project(P0,i,W,H):
 q=(P0-C[i])@R[i];dep=np.linalg.norm(q,axis=-1);xx=np.mod(np.arctan2(q[...,0],-q[...,2]),2*np.pi)*W/(2*np.pi)-.5;yy=(.5-np.arcsin(np.clip(q[...,1]/np.maximum(dep,1e-8),-1,1))/np.pi)*H-.5;return xx.astype('f4'),yy.astype('f4'),dep
# Bounding metric atlas tiles, corridor within 10m of actual path.
# The atlas is appearance support, NOT a walkable-area authorization.
pitch=.04;tileM=7.2;N=int(round(tileM/pitch));lo=np.floor((path.min(0)-10)/tileM)*tileM;hi=np.ceil((path.max(0)+10)/tileM)*tileM;NX,NZ=np.round((hi-lo)/tileM).astype(int);H=NZ*N;W=NX*N;A=np.zeros((H,W,4),'u1');SUP=np.zeros((H,W),'u1');depthSupport=np.zeros((H,W),'u1');rows=[];t0=time.time();seg0=path[:-1];seg=path[1:]-path[:-1];den=(seg*seg).sum(1)
for iz in range(NZ):
 for ix in range(NX):
  x0=lo[0]+ix*tileM;z0=lo[1]+iz*tileM;X,Z=np.meshgrid(x0+(np.arange(N,dtype='f4')+.5)*pitch,z0+(np.arange(N,dtype='f4')+.5)*pitch);DX=np.stack([X,Z],-1);rel=DX[...,None,:]-seg0;u=np.clip((rel*seg).sum(-1)/np.maximum(den,1e-8),0,1);dist=np.min(np.linalg.norm(rel-u[...,None]*seg,axis=-1),axis=-1);region=dist<10.0
  if region.sum()<100:continue
  Y=plane[0]*(X-base[0])+plane[1]*(Z-base[1])+plane[2];P0=np.stack([X,Y,Z],-1).astype('f4');mid=np.array([x0+tileM/2,z0+tileM/2]);idx=np.argsort(np.linalg.norm(path-mid,axis=-1))[:10];stack=[];weights=[];supports=[]
  for j0 in idx:
   i=int(j0);im=img(i);hh,ww=im.shape[:2];x,y,d=project(P0,i,ww,hh);xm,ym,_=project(P0,i,MW,MH);good=cv2.remap(masks[i].astype('u1'),xm,ym,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0;xd,yd,_=project(P0,i,WD,HD);ds=cv2.remap(DEP[i],xd,yd,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
   agreeDepth=(ds>0)&(abs(ds-d)<np.maximum(.45,.075*d));reject=(ds>0)&(abs(ds-d)>=np.maximum(.65,.10*d));col=cv2.remap(im,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype('f4')/255.;good&=region&(d<15)&(~reject)&(col.max(-1)<.99)
   weight=np.where(good,((C[i,1]-Y)/np.maximum(d,1))**2,0);stack.append(np.where(good[...,None],col,np.nan));weights.append(weight);supports.append(agreeDepth&good)
  V=np.stack(stack);w=np.stack(weights);s=np.stack(supports);num=(w>0).sum(0)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(V,axis=0)
  err=np.max(abs(V-med),axis=-1);agr=(err<.105)&(w>0);cnt=agr.sum(0);dcount=(agr&s).sum(0);good=(cnt>=3);wa=w*agr;rgb=np.nansum(V*wa[...,None],axis=0)/np.maximum(wa.sum(0)[...,None],1e-8);rgb[~good]=0;out=np.concatenate([(rgb*255).clip(0,255).astype('u1'),(good*255).astype('u1')[...,None]],-1);ys=slice(iz*N,(iz+1)*N);xs=slice(ix*N,(ix+1)*N);A[ys,xs]=out;SUP[ys,xs]=cnt.astype('u1');depthSupport[ys,xs]=dcount.astype('u1');rows.append({'tile':[int(ix),int(iz)],'supportPixels':int(good.sum()),'depthAgreedPixels':int((dcount>0).sum()),'regionPixels':int(region.sum()),'medianContributorCount':float(np.median(cnt[good]))if good.any()else 0});print(rows[-1],round(time.time()-t0,1),flush=True)
cv2.imwrite(str(D/'join-ground-dusk-atlas.png'),A);cv2.imwrite(str(D/'join-ground-contributors.png'),SUP);cv2.imwrite(str(D/'join-ground-depth-support.png'),depthSupport)
rep={'originXZ':lo.tolist(),'pitchM':pitch,'atlasSize':[int(W),int(H)],'planeABC':plane.tolist(),'planeOriginXZ':base.tolist(),'trainViews':len(cam),'appearanceHoldoutsOpened':False,'supportedPixels':int((A[...,3]>0).sum()),'supportedAreaM2':float((A[...,3]>0).sum()*pitch**2),'reverseDepthCorroboratedAreaM2':float(((A[...,3]>0)&(depthSupport>0)).sum()*pitch**2),'candidateCorridorAreaM2':sum(q['regionPixels']for q in rows)*pitch**2,'tileRows':rows,'limits':'Observed ground appearance in capture lighting; semantic boundaries, approximate plane and camera pose, no absolute albedo. At least three color agreeing train observations on independent validated ground plane; reverse-depth corroboration kept as a separate per-pixel field, contradictions rejected; not navigability/ground truth. Holes remain transparent.'}
(D/'join-ground-atlas-1541-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)

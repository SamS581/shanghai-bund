"""Archival single-view day and robust training-only 2026 night
surface colors for the physical mapped Super Brand Mall envelope.
Dynamic advertising panels explicitly masked; no content copied.
All whole-photo reserve excluded from bake; separate same support
evaluation. Approximate height from source 1575."""
import numpy as np,cv2,json,time,warnings,math
from pathlib import Path
from functools import lru_cache
from PIL import Image,ImageDraw
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'superbrand-facades-1576';D.mkdir(exist_ok=True);height=json.load(open(P/'superbrand-mall-1575/mall-height-1575-public.json'));p=np.array(height['projectedCorniceXz']);base=height['assumedGradeY'];H0=height['estimatedCorniceHeightM'];signed=np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))
if signed<0:p=p[::-1]
fit=json.load(open(P/'pearl-ring-aerial-fit-1521/ring-aerial-fit-1521-public.json'));Ca=np.array(fit['cameraCandidateXYZ']);Fa=np.array(fit['cameraForwardCandidate']);rt=np.cross(Fa,[0,1,0]);rt/=np.linalg.norm(rt);up=np.cross(rt,Fa);ro=fit['parameters'][4];rt,up=rt*np.cos(ro)+up*np.sin(ro),up*np.cos(ro)-rt*np.sin(ro);fx=1000*35/35.7*fit['parameters'][5];cy=1000/3+fit['parameters'][6]
dayim=cv2.imread(str(P/'licensed-reference-1518/pearl_ring_aerial_2023.jpg'),cv2.IMREAD_REDUCED_COLOR_2);dh,dw=dayim.shape[:2];fac=np.zeros((667,1000),'u1');cv2.fillPoly(fac,[np.array([[700,70],[817,103],[999,102],[999,285],[936,304],[813,274],[742,262],[694,235]],'i4')],255);fac=cv2.erode(fac,np.ones((5,5),'u1'));ads=np.zeros_like(fac)
for rect in [(694,104,733,198),(780,123,824,207),(914,131,999,250)]:
 cv2.rectangle(ads,rect[:2],rect[2:],255,-1)
# Wider gate near mapped projected rectangles and cover potentially
# changing advertisement content in either source date.
ads=cv2.dilate(ads,np.ones((15,15),'u1'))
allq=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'));rc=np.array([945.974,-50.304]);files={f.stem:f for fo in[P/'original-panoramas-1497',P/'original-panoramas-1504']for f in fo.glob('*.jpg')};train=[q for q in allq if q['sequence']=='r2KyS04ZVvRltxAJsOonIe'and q['role']=='train-candidate'and q['id']in files and abs(np.linalg.norm(np.array(q['candidateCameraLocalM'],float)[[0,2]]-rc)-58.75)<4.25];hold=[q for q in allq if q['sequence']=='r2KyS04ZVvRltxAJsOonIe'and q['role']=='appearance-reserve'and q['id']in files and abs(np.linalg.norm(np.array(q['candidateCameraLocalM'],float)[[0,2]]-rc)-58.75)<4.25];C=np.array([[q['candidateCameraLocalM'][0],8.67,q['candidateCameraLocalM'][2]]for q in train],'f4');R=np.array([q['rotationCameraToWorld']for q in train],'f4');cv2.setNumThreads(2)
@lru_cache(maxsize=6)
def im(i):return cv2.imread(str(files[train[i]['id']]),cv2.IMREAD_REDUCED_COLOR_2).astype('f4')/255.
def photo(P0,i):
 q=(P0-C[i])@R[i];d=np.linalg.norm(q,axis=-1);I=im(i);h,w=I.shape[:2];u=(np.mod(np.arctan2(q[...,0],-q[...,2]),2*np.pi)*w/(2*np.pi)-.5).astype('f4');v=((.5-np.arcsin(np.clip(q[...,1]/np.maximum(d,1e-6),-1,1))/np.pi)*h-.5).astype('f4');return cv2.remap(I,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def blocked(A,B,idx):
 d=B-A;occ=np.zeros(len(B),bool)
 for i,(a,b) in enumerate(zip(p,np.roll(p,-1,axis=0))):
  if i==idx:continue
  e=b-a;k=cross(d,e);v=a-A;good=abs(k)>1e-8;t=cross(v,e)/np.where(good,k,1);u=cross(v,d)/np.where(good,k,1);occ|=good&(t>.003)&(t<.995)&(u>0)&(u<1)
 return occ
rows=[];texlist=[];nearlist=[];start=time.time()
for k,(a,b) in enumerate(zip(p,np.roll(p,-1,axis=0))):
 e=b-a;L=np.linalg.norm(e);n=np.array([e[1],-e[0]])/L;M=(a+b)/2;HH=int(np.ceil(H0/.16));WW=max(2,int(np.ceil(L/.16)));u=(np.arange(WW)+.5)/WW;v=(np.arange(HH)+.5)/HH;XZ=a+u[:,None]*e;y=base+H0*(1-v);P0=np.stack(np.broadcast_arrays(XZ[None,:,0],y[:,None],XZ[None,:,1]),-1).astype('f4')
 # Project archival 2023 candidate, manual gate source building and
 # billboard rectangles. This same geometry gate masks billboards in
 # current photos, and all saturated changing content is conservative.
 d=P0-Ca;dep=d@Fa;ax=(500+fx*(d@rt)/np.maximum(dep,1e-6)).astype('f4');ay=(cy-fx*(d@up)/np.maximum(dep,1e-6)).astype('f4');ad=cv2.remap(ads,ax,ay,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0;fa=cv2.remap(fac,ax,ay,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0;front=np.dot(Ca[[0,2]]-M,n)/np.linalg.norm(Ca[[0,2]]-M);vis=~blocked(Ca[[0,2]],XZ,k);dayOK=(dep>0)&fa&~ad&(front>.18)&vis[None,:]&(y[:,None]>base+3)
 dc=cv2.remap(dayim,ax*dw/1000,ay*dh/667,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);dc[~dayOK]=0;day=np.dstack([dc,dayOK.astype('u1')*255]);dayname=f'face-{k:02d}-day-private.png';cv2.imwrite(str(D/dayname),day)
 vs=C[:,[0,2]]-M;dist=np.linalg.norm(vs,axis=1);inc=vs@n/np.maximum(dist,1e-8);rank=np.where(inc>.20,np.maximum(inc,0)**1.3/np.maximum(dist,1),0.);ids=[]
 for i in np.argsort(rank)[::-1]:
  if rank[i]<=0:break
  if blocked(C[i,[0,2]],M[None],k)[0]or any(np.linalg.norm(C[i]-C[j])<7.5 for j in ids):continue
  ids.append(int(i))
  if len(ids)>=8:break
 night=np.zeros((HH,WW,4),'u1');near=np.zeros((HH,WW,3),'u1')
 if len(ids)>=3:
  v=[]
  for i in ids:
   z=photo(P0,i);valid=(~blocked(C[i,[0,2]],XZ,k))[None,:]&(y[:,None]>base+3)&(~ad)&(z.max(-1)-z.min(-1)<.63)&(z.min(-1)<.94);v.append(np.where(valid[...,None],z,np.nan))
  ar=np.stack(v)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(ar,axis=0);delta=np.nanmean(abs(ar-med),axis=-1)
  ok=np.isfinite(delta)&(delta<.09);support=ok.sum(0);valid=support>=3;idx=ok.argmax(0);pick=np.take_along_axis(ar,idx[None,:,:,None],0)[0];color=.55*np.nan_to_num(pick)+.45*np.nan_to_num(med);night[:,:,:3]=(color*255).clip(0,255).astype('u1');night[:,:,3]=valid.astype('u1')*255;near=(np.nan_to_num(ar[0])*255).clip(0,255).astype('u1')
  # Conservative removal of highly saturated candidate ad portions.
  night[:,:,:3][~valid]=0
 nightname=f'face-{k:02d}-night-private.png';cv2.imwrite(str(D/nightname),night);texlist.append(night);nearlist.append(near)
 rows.append({'edge':k,'startXZ':a.tolist(),'endXZ':b.tolist(),'bottomY':base,'topY':base+H0,'atlasWidth':WW,'atlasHeight':HH,'dayTexture':dayname,'nightTexture':nightname,'daySourceTexels':int(dayOK.sum()),'nightSupportedTexels':int((night[:,:,3]>0).sum()),'daySourceAreaM2':float(dayOK.mean()*L*H0),'nightSupportedAreaM2':float((night[:,:,3]>0).mean()*L*H0),'excludedProjectedAdTexels':int(ad.sum()),'nightTrainingViews':len(ids)})
 print('mall face',k,rows[-1]['nightSupportedTexels'],rows[-1]['daySourceTexels'],round(time.time()-start,1),flush=True)
# Same actual independent whole photo reserve, projection of physical
# polygon surfaces; evaluation only on baked support for the candidate.
out=[];W=H=512;f0=W/2/np.tan(np.deg2rad(45));X,Y=np.meshgrid((np.arange(W)+.5-W/2)/f0,(H/2-np.arange(H)-.5)/f0);ctr=p.mean(0)
for idx in np.linspace(0,len(hold)-1,min(12,len(hold))).astype(int):
 q=hold[idx];c=np.array([q['candidateCameraLocalM'][0],8.67,q['candidateCameraLocalM'][2]]);ro=np.array(q['rotationCameraToWorld']);F0=np.array([ctr[0],base+H0*.5,ctr[1]])-c;F0/=np.linalg.norm(F0);r0=np.cross(F0,[0,1,0]);r0/=np.linalg.norm(r0);u0=np.cross(r0,F0);ray=F0+X[...,None]*r0+Y[...,None]*u0;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);r1=ray@ro;src=cv2.imread(str(files[q['id']]),cv2.IMREAD_REDUCED_COLOR_2);hh,ww=src.shape[:2];u=(np.mod(np.arctan2(r1[...,0],-r1[...,2]),2*np.pi)*ww/(2*np.pi)-.5).astype('f4');v=((.5-np.arcsin(np.clip(r1[...,1],-1,1))/np.pi)*hh-.5).astype('f4');ref=cv2.remap(src,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype('f4')/255
 td=np.full((H,W),np.inf,'f4');idx0=np.full((H,W),-1,'i2');uu=np.zeros((H,W),'f4');vv=np.zeros_like(uu)
 for i,z in enumerate(rows):
  a=np.array(z['startXZ']);b=np.array(z['endXZ']);d=b-a;q0=ray[...,[0,2]];den=cross(q0,d);valid=abs(den)>1e-8;t=cross(a-c[[0,2]],d)/np.where(valid,den,1);u=cross(a-c[[0,2]],q0)/np.where(valid,den,1);v=(base+H0-c[1]-ray[...,1]*t)/H0;good=valid&(t>0)&(t<td)&(u>0)&(u<1)&(v>0)&(v<1);td[good]=t[good];idx0[good]=i;uu[good]=u[good];vv[good]=v[good]
 ar=np.zeros_like(ref);ne=np.zeros_like(ref);valid=np.zeros((H,W),bool)
 for i,T in enumerate(texlist):
  ok=idx0==i
  if not ok.any():continue
  h,w=T.shape[:2];u=(uu[ok]*w-.5).astype('f4');v=(vv[ok]*h-.5).astype('f4');a=np.concatenate([cv2.remap(T,u[k:k+16000][None],v[k:k+16000][None],cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)[0]for k in range(0,len(u),16000)]);b=np.concatenate([cv2.remap(nearlist[i],u[k:k+16000][None],v[k:k+16000][None],cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)[0]for k in range(0,len(u),16000)]);ar[ok]=a[:,:3]/255.;ne[ok]=b/255.;valid[ok]=a[:,3]>0
 valid=cv2.erode(valid.astype('u1'),np.ones((3,3),'u1'))>0;n=int(valid.sum())
 if n>100:out.append({'holdoutIndex':int(idx),'supportedPixels':n,'atlasMAE':float(abs(ar-ref)[valid].mean()),'nearestMAE':float(abs(ne-ref)[valid].mean())})
 print('mall holdout',out[-1] if n>100 else n,flush=True)
rep={'mappedWay':'40779113','heightCandidateM':H0,'daySourceTexels':sum(z['daySourceTexels']for z in rows),'daySourceAreaM2':sum(z['daySourceAreaM2']for z in rows),'nightSupportedTexels':sum(z['nightSupportedTexels']for z in rows),'nightSupportedAreaM2':sum(z['nightSupportedAreaM2']for z in rows),'projectedAdExcludedTexels':sum(z['excludedProjectedAdTexels']for z in rows),'faces':rows,'holdouts':out,'meanNightMAE':float(np.mean([q['atlasMAE']for q in out]))if out else None,'meanNearestMAE':float(np.mean([q['nearestMAE']for q in out]))if out else None,'limits':'Approximate static mapped envelope, archival day appearance single reference only. 2026 night three-view gated RGB, dynamic displays manually masked in common projection and saturation gated; no guarantee all content excluded. Holdouts comparison on eligible support, not whole-image visual fidelity.'};(D/'mall-facades-1576-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items()if k not in ['faces','holdouts']},flush=True)

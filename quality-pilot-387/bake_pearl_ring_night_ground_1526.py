"""Calibrated 2026 night appearance on the known ring deck plane.
4.2m relative camera height selected by disjoint-camera ground fit.
Training photos only. Cityscapes local research inference + robust
multi-view color agreement; low support stays transparent. All photos
and source derivatives owner-only; no model weights redistribution."""
import cv2,numpy as np,json,hashlib,time,math
from pathlib import Path
import onnxruntime as ort
from functools import lru_cache
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'pearl-ring-night-ground-1526';D.mkdir(exist_ok=True)
r=json.load(open(P/'pearl-ring-physical-1523/ring-physical-1523-public.json'));fit=json.load(open(P/'pearl-ring-ground-1524/ring-ground-1524-public.json'));h=fit['fit']['peakHeightM'];assert abs(h-fit['reserve']['peakHeightM'])<=.15
ctr=np.array(r['centerXZ']);R0=r['publishedDiameterM']/2;Y=r['deckY']
poses=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'));cam=[q for q in poses if q.get('sequence')=='r2KyS04ZVvRltxAJsOonIe'and q['role']=='train-candidate'];cam=[q for q in cam if abs(np.linalg.norm(np.array([q['candidateCameraLocalM'][0],q['candidateCameraLocalM'][2]])-ctr)-R0)<4.25]
C=np.array([[q['candidateCameraLocalM'][0],Y+h,q['candidateCameraLocalM'][2]]for q in cam],dtype='f4');R=np.array([q['rotationCameraToWorld']for q in cam],dtype='f4');files={f.stem:f for folder in(P/'original-panoramas-1497',P/'original-panoramas-1504')for f in folder.glob('*.jpg')}
W,H=1024,512;N=320;f=N/2/np.tan(np.deg2rad(56.));X,Y2=np.meshgrid((np.arange(N,dtype='f4')+.5-N/2)/f,(N/2-np.arange(N,dtype='f4')-.5)/f)
theta=(np.arange(W,dtype='f4')+.5)/W*2*np.pi;el=(.5-(np.arange(H,dtype='f4')+.5)/H)*np.pi;th,ee=np.meshgrid(theta,el);RAY=np.stack([np.sin(th)*np.cos(ee),np.sin(ee),-np.cos(th)*np.cos(ee)],-1).astype('f4')
SO=ort.SessionOptions();SO.intra_op_num_threads=2;SO.inter_op_num_threads=1;m=ort.InferenceSession('/tmp/join-model/model_quantized.onnx',sess_options=SO,providers=['CPUExecutionProvider']);inp=m.get_inputs()[0].name
cv2.setNumThreads(1);mu=np.array([.485,.456,.406],dtype='f4');std=np.array([.229,.224,.225],dtype='f4')
views=[]
for pitch in [-.68]:
 for a in np.arange(4)*np.pi/2:
  fw=np.array([np.sin(a)*np.cos(pitch),np.sin(pitch),-np.cos(a)*np.cos(pitch)],'f4');right=np.array([np.cos(a),0,np.sin(a)],'f4');up=np.cross(right,fw);vr=fw+X[...,None]*right+Y2[...,None]*up;vr/=np.linalg.norm(vr,axis=-1,keepdims=True)
  sx=(np.mod(np.arctan2(vr[...,0],-vr[...,2]),2*np.pi)*W/(2*np.pi)-.5).astype('f4');sy=((.5-np.arcsin(vr[...,1])/np.pi)*H-.5).astype('f4')
  z=RAY@fw;u=(RAY@right)/np.maximum(z,.001);v=(RAY@up)/np.maximum(z,.001);px=(N/2+u*f-.5).astype('f4');py=(N/2-v*f-.5).astype('f4');valid=(z>0)&(px>1)&(px<N-2)&(py>1)&(py<N-2);w=np.where(valid,z**4,0).astype('f4');views.append((sx,sy,px,py,w))
t0=time.time();rows=[];masks=[]
for i,q in enumerate(cam):
 path=D/f'mask-{i:03d}-private.png'
 if path.exists():mask=cv2.imread(str(path),0)>0
 else:
  im=cv2.imread(str(files[q['id']]),cv2.IMREAD_REDUCED_COLOR_4);assert im is not None;im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA);ground=np.zeros((H,W),'f4');dyn=np.zeros_like(ground);weight=np.zeros_like(ground)
  for sx,sy,px,py,w in views:
   patch=cv2.remap(im,sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);a=(patch[:,:,::-1].astype('f4')/255.-mu)/std;log=m.run(None,{inp:a.transpose(2,0,1)[None]})[0][0];log-=np.max(log,axis=0);prob=np.exp(log);prob/=prob.sum(axis=0)
   pg=cv2.resize(prob[0]+prob[1],(N,N),interpolation=cv2.INTER_LINEAR);pd=cv2.resize(prob[11:19].sum(0),(N,N),interpolation=cv2.INTER_LINEAR);ground+=cv2.remap(pg,px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*w;dyn+=cv2.remap(pd,px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*w;weight+=w
  ground/=np.maximum(weight,1e-6);dyn/=np.maximum(weight,1e-6);bad=cv2.dilate((dyn>.25).astype('u1'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))>0;mask=(ground>.43)&(~bad)&(weight>.01)&(ee<-.18);cv2.imwrite(str(path),mask.astype('u1')*255)
 masks.append(mask);rows.append({'cameraIndex':i,'groundMaskFraction':float(mask.mean())});print('mask',i,round(mask.mean(),4),round(time.time()-t0,1),flush=True)
masks=np.asarray(masks)
@lru_cache(maxsize=14)
def img(i):
 a=cv2.imread(str(files[cam[i]['id']]),cv2.IMREAD_REDUCED_COLOR_4);assert a is not None;return a
def project(P0,i,W,H):
 q=(P0-C[i])@R[i];dep=np.linalg.norm(q,axis=-1);xx=np.mod(np.arctan2(q[...,0],-q[...,2]),2*np.pi)*W/(2*np.pi)-.5;yy=(.5-np.arcsin(np.clip(q[...,1]/np.maximum(dep,1e-8),-1,1))/np.pi)*H-.5;return xx.astype('f4'),yy.astype('f4'),dep
T=32;Q=288;H2=176;radius=np.linspace(R0-3.75+.5*7.5/H2,R0+3.75-.5*7.5/H2,H2,dtype='f4');A=[];counts=[]
for tile in range(T):
 angle=(tile+(np.arange(Q,dtype='f4')+.5)/Q)/T*2*np.pi;ang,rr=np.meshgrid(angle,radius);X=ctr[0]+np.cos(ang)*rr;Z=ctr[1]+np.sin(ang)*rr;P0=np.stack([X,np.full_like(X,Y),Z],-1).astype('f4');v0=np.array([ctr[0]+R0*np.cos(angle.mean()),ctr[1]+R0*np.sin(angle.mean())]);idx=np.argsort(np.linalg.norm(C[:,[0,2]]-v0,axis=1))[:14]
 stack=[];weight=[]
 for i in idx:
  a=img(int(i));hh,ww=a.shape[:2];x,y,dep=project(P0,int(i),ww,hh);x0,y0,_=project(P0,int(i),W,H);mv=cv2.remap(masks[i].astype('u1'),x0,y0,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0;im=cv2.remap(a,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype('f4')/255.;v=(mv&(dep<14)&(dep>h)&(im.max(-1)<.99));stack.append(np.where(v[...,None],im,np.nan));weight.append(np.where(v,(h/dep)**2,0))
 V=np.stack(stack);w=np.stack(weight);num=np.sum(w>0,axis=0);withwarn=np.errstate(invalid='ignore')
 with withwarn:med=np.nanmedian(V,axis=0)
 err=np.max(abs(V-med),axis=-1);agree=(err<.12)&(w>0);wa=w*agree;cnt=agree.sum(0);good=(num>=3)&(cnt>=3);rgb=np.nansum(V*wa[...,None],axis=0)/np.maximum(wa.sum(0)[...,None],1e-8);rgb[~good]=0;out=np.concatenate([np.clip(rgb*255,0,255).astype('u1'),(good*255).astype('u1')[...,None]],-1);cv2.imwrite(str(D/f'tile-{tile:02d}-night.png'),out);cv2.imwrite(str(D/f'tile-{tile:02d}-support.png'),cnt.astype('u1'));A.append(out);counts.append({'tile':tile,'supportedPixels':int(good.sum()),'candidateObservations':int(num.sum()),'medianContributors':float(np.median(cnt[good]))if good.any()else 0});print('tile',counts[-1],flush=True)
A=np.concatenate(A,axis=1);cv2.imwrite(str(D/'ring-night-ground-atlas.png'),A);area=2*np.pi*R0*7.5;support=float(np.mean(A[...,3]>0));rep={'relativeCameraHeightM':h,'trainCameras':len(cam),'appearanceHoldoutUsed':False,'physicalAreaM2':area,'atlasDimensions':[T*Q,H2],'supportedFraction':support,'supportedAreaM2':area*support,'tiles':counts,'maskRows':rows,'limits':'Source night radiance, not physical diffuse albedo; projected onto approximately fitted ring plane. Three agreeing TRAIN observations, semantic masks conservative and imperfect, unobserved texels transparent. Need independent whole-photo evaluation before selection.'}
(D/'ring-night-ground-1526-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)

"""Whole-photo reserved static pavement evaluation of 1571 route
atlas against same support nearest-training appearance. Holdout photos
only read after bake; semantic masks evaluation only. No source pixels
published. Image-pose y correction interpolated from TRAIN captures,
not fitted from holdout image colors."""
import cv2,numpy as np,json,time
from pathlib import Path
from scipy.spatial.transform import Rotation
import onnxruntime as ort
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'west-full-ground-hires-1573';S=P/'west-full-feature-refine-1559';cam=json.load(open(S/'camera-list-1559-private.json'));c=np.load(S/'west-full-corrected-1559-private.npz');C=c['C'];R=c['R'];g=np.load(P/'west-full-ground-direct-1570/direct-ground-profile-private.npz');path=g['cameraPath'];ss=g['cameraStation'];st=g['station'];yy=g['smoothedY'];report=json.load(open(D/'full-west-hires-1573-public.json'));pitch=report['texelPitchM'];half=report['atlasWidthCandidateM']/2
metadata=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'));meta={q['id']:q for q in metadata};files={f.stem:f for fo in[P/'original-panoramas-1497',P/'original-panoramas-1504']for f in fo.glob('*.jpg')};allh=[q for q in metadata if q['role']=='appearance-reserve' and q['sequence']!='r2KyS04ZVvRltxAJsOonIe' and q['id']in files]
A=cv2.imread(str(D/'full-west-dusk-atlas-private.png'),cv2.IMREAD_UNCHANGED);N=cv2.imread(str(D/'full-west-nearest-private.png'));assert A is not None and N is not None
# Model inference uses same prior semantic labels only in holdout
# eligibility, never provides color to training. Use rectilinear patches
# for downward and horizontal orientation.
W,H=1024,512;theta=(np.arange(W,dtype='f4')+.5)/W*2*np.pi;el=(.5-(np.arange(H,dtype='f4')+.5)/H)*np.pi;th,ee=np.meshgrid(theta,el);RAY=np.stack([np.sin(th)*np.cos(ee),np.sin(ee),-np.cos(th)*np.cos(ee)],-1).astype('f4');N0=448;f=N0/2/np.tan(np.deg2rad(52));X,Y=np.meshgrid((np.arange(N0,dtype='f4')+.5-N0/2)/f,(N0/2-np.arange(N0,dtype='f4')-.5)/f)
SO=ort.SessionOptions();SO.intra_op_num_threads=2;SO.inter_op_num_threads=1;model=ort.InferenceSession('/tmp/join-model/model_quantized.onnx',sess_options=SO,providers=['CPUExecutionProvider']);inp=model.get_inputs()[0].name;mu=np.array([.485,.456,.406],dtype='f4');std=np.array([.229,.224,.225],dtype='f4');views=[];cv2.setNumThreads(2)
for pitch0 in [0.,-.62]:
 for th0 in np.arange(4)*np.pi/2:
  F=np.array([np.sin(th0)*np.cos(pitch0),np.sin(pitch0),-np.cos(th0)*np.cos(pitch0)],'f4');right=np.array([np.cos(th0),0,np.sin(th0)],'f4');up=np.cross(right,F);ray=F+X[...,None]*right+Y[...,None]*up;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);sx=(np.mod(np.arctan2(ray[...,0],-ray[...,2]),2*np.pi)*W/(2*np.pi)-.5).astype('f4');sy=((.5-np.arcsin(ray[...,1])/np.pi)*H-.5).astype('f4');z=RAY@F;u=(RAY@right)/np.maximum(z,.001);v=(RAY@up)/np.maximum(z,.001);px=(N0/2+u*f-.5).astype('f4');py=(N0/2-v*f-.5).astype('f4');valid=(z>0)&(px>1)&(px<N0-2)&(py>1)&(py<N0-2);w=np.where(valid,z**4,0).astype('f4');views.append((sx,sy,px,py,w))
def mask(im):
 im0=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA);scores=np.zeros((19,H,W),'f4');wt=np.zeros((H,W),'f4')
 for sx,sy,px,py,w in views:
  patch=cv2.remap(im0,sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);aa=(patch[:,:,::-1].astype('f4')/255.-mu)/std;log=model.run(None,{inp:aa.transpose(2,0,1)[None]})[0][0];log-=np.max(log,axis=0);prob=np.exp(log);prob/=prob.sum(0)
  for k in range(19):
   b=cv2.resize(prob[k],(N0,N0),interpolation=cv2.INTER_LINEAR);scores[k]+=cv2.remap(b,px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*w
  wt+=w
 lab=scores.argmax(0).astype('u1');conf=scores.max(0)/np.maximum(wt,1e-6);bad=(wt<.01)|(conf<.45)|(lab>=2);bad=cv2.dilate(bad.astype('u1'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))>0;return (~bad).astype('u1')
def chart(s,l):
 x=np.interp(s,ss,path[:,0]);z=np.interp(s,ss,path[:,1]);ds=2.;x1=np.interp(np.clip(s+ds,0,ss[-1]),ss,path[:,0]);x0=np.interp(np.clip(s-ds,0,ss[-1]),ss,path[:,0]);z1=np.interp(np.clip(s+ds,0,ss[-1]),ss,path[:,1]);z0=np.interp(np.clip(s-ds,0,ss[-1]),ss,path[:,1]);d=np.maximum(np.hypot(x1-x0,z1-z0),1e-6);u=-(z1-z0)/d;v=(x1-x0)/d;return np.stack([x+u*l,np.interp(s,st,yy),z+v*l],-1)
rows=[];t=time.time();dpath=np.diff(path,axis=0);len2=np.sum(dpath*dpath,axis=1)
for q in allh:
 raw=np.array(q['candidateCameraLocalM'],float);XZ=raw[[0,2]]
 if not np.all(np.isfinite(XZ)):continue
 u=np.clip(np.sum((XZ-path[:-1])*dpath,axis=1)/np.maximum(len2,1e-8),0,1);p0=path[:-1]+u[:,None]*dpath;dis=np.linalg.norm(p0-XZ,axis=1);k=int(np.argmin(dis));s0=ss[k]+u[k]*(ss[k+1]-ss[k])
 if dis[k]>8 or s0<1 or s0>ss[-1]-1:continue
 # Interpolate TRAIN corrected camera altitude by distance to capture
 # path; do not use heldout photo to calibrate.
 c0=raw.copy();c0[1]=np.interp(s0,ss,C[:,1]);rot=np.array(q['rotationCameraToWorld'],float)
 # Interpolated nearest train correction of orientation; previous
 # provider orientation to actual candidate. No holdout color used.
 ds=abs(ss-s0);i=int(np.argmin(ds));base=np.array(meta[cam[i]['id']]['rotationCameraToWorld']);rot=(R[i]@base.T)@rot
 im=cv2.imread(str(files[q['id']]),cv2.IMREAD_REDUCED_COLOR_2);gmask=mask(im)
 svals=np.arange(max(0,s0-9),min(ss[-1],s0+9),.14);lvals=np.arange(-half+.15,half-.15,.14);S0,L0=np.meshgrid(svals,lvals,indexing='ij');P0=chart(S0,L0);qq=(P0-c0)@rot;dep=np.linalg.norm(qq,axis=-1);u=np.mod(np.arctan2(qq[...,0],-qq[...,2]),2*np.pi)/(2*np.pi);v=.5-np.arcsin(np.clip(qq[...,1]/dep,-1,1))/np.pi;hh,ww=im.shape[:2];col=cv2.remap(im,(u*ww-.5).astype('f4'),(v*hh-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype('f4')/255.;good=(cv2.remap(gmask,(u*W-.5).astype('f4'),(v*H-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0)&(dep>3)&(dep<12)&(c0[1]-P0[...,1]>2.8)&(c0[1]-P0[...,1]<6.0)
 ax=((L0+half)/pitch-.5).astype('f4');ay=(S0/pitch-.5).astype('f4');av=cv2.remap(A,ax,ay,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT);nv=cv2.remap(N,ax,ay,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT);ok=good&(av[...,3]>0);n=int(ok.sum())
 if n>50:
  ea=float(np.abs(av[...,:3]/255.-col)[ok].mean());en=float(np.abs(nv/255.-col)[ok].mean());rows.append({'stationM':float(s0),'projectedStaticGroundSamples':int(good.sum()),'supportedSamples':n,'atlasMAE':ea,'nearestMAE':en,'cameraHorizontalOffsetM':float(dis[k])})
 print('holdout',rows[-1]if n>50 else {'stationM':s0,'samples':n},round(time.time()-t,1),flush=True)
rep={'wholeReservedPhotosEvaluated':len(rows),'rows':rows,'meanAtlasMAE':float(np.mean([q['atlasMAE']for q in rows]))if rows else None,'meanNearestMAE':float(np.mean([q['nearestMAE']for q in rows]))if rows else None,'limits':'Entire reserved images, inferred filtered static ground pixels, same supported region comparison to best single training source. Interpolated train geometry calibration; no holdout pose optimization. Not absolute ground survey or full-image quality.'};(D/'full-west-hires-holdout-1578-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)

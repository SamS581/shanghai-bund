"""Register independent walking-height public CC0 photos to measured multi-view
architectural tracks from the native dusk capture. Reserve feature tracks,
constrain camera to plausible physical promenade, save all measured tracks.
No production texture use unless separately validated."""
import cv2, numpy as np, json, itertools
from PIL import Image,ImageOps
from pathlib import Path
from scipy.optimize import least_squares
cv2.setNumThreads(1)
p=Path('quality-pilot-387');out=p/'commons-day-568'
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train']
poses=sorted(poses,key=lambda q:q['cameraLocalM'][2])
E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
plane=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']
def gy(x,z):
 a,b,c=plane['planeYXZ'];y=a*x+b*z+c
 for q in plane['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def pathx(z):return np.interp(z,E[:,0],E[:,1])
sift=cv2.SIFT_create(nfeatures=4500,contrastThreshold=.012,edgeThreshold=15)
def feats(A,mask=None):
 g=cv2.cvtColor(A,cv2.COLOR_RGB2GRAY);g=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(10,8)).apply(g)
 k,d=sift.detectAndCompute(g,mask)
 if d is None:return np.zeros((0,2)),np.zeros((0,128),'f4')
 return np.array([a.pt for a in k]),np.sqrt(d/np.maximum(d.sum(1,keepdims=True),1e-8))
W,H=1400,1000;f=W/(2*np.tan(np.radians(105)/2));u,v=np.meshgrid(np.arange(W),np.arange(H));rays=np.stack(((u-W/2)/f,(v-H*.61)/f,np.ones_like(u)),axis=-1)
S=[]
for z in np.linspace(-190,245,18):
 q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z))
 im=np.array(Image.open(Path('native-route-train')/(q['id']+'.jpg')).convert('RGB'))
 for angle in [120,180]: # clockwise from east towards south; nominal SW and west
  fw=np.array([np.cos(np.radians(angle)),0,np.sin(np.radians(angle))]);rr=np.cross(fw,[0,1,0]);dd=np.cross(fw,rr);R=np.stack((rr,dd,fw));world=rays@R;local=world@np.array(q['rotationCameraToWorld']);n=np.linalg.norm(local,axis=-1)
  U=(np.arctan2(local[...,0],-local[...,2])%(2*np.pi))/(2*np.pi)*im.shape[1]-.5;V=(.5-np.arcsin(np.clip(local[...,1]/n,-1,1))/np.pi)*im.shape[0]-.5
  A=cv2.remap(im,U.astype('f4'),V.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);mask=np.ones((H,W),'u1')*255;mask[int(H*.83):]=0
  xy,D=feats(A,mask);ray=np.c_[(xy[:,0]-W/2)/f,(xy[:,1]-H*.61)/f,np.ones(len(xy))]@R;ray/=np.linalg.norm(ray,axis=1,keepdims=True)
  S.append(dict(C=np.array(q['cameraLocalM']),R=R,xy=xy,d=D,ray=ray,id=q['id']))
 print('source',z,flush=True)
def solve(t):
 A=np.zeros((3,3));b=np.zeros(3)
 for i,j in t:
  a=S[i];n=np.eye(3)-np.outer(a['ray'][j],a['ray'][j]);A+=n;b+=n@a['C']
 try:return np.linalg.solve(A,b)
 except:return None
def err(P,t):
 e=[]
 for i,j in t:
  a=S[i];v=(P-a['C'])@a['R'].T
  if v[2]<1:e.append(1e3);continue
  e.append(np.linalg.norm(v[:2]/v[2]*f+[W/2,H*.61]-a['xy'][j]))
 return np.array(e)
def tri(t):
 # Do not count overlapping crops of one panorama as independent geometry.
 d={S[i]['id']:(i,j) for i,j in t};t=list(d.values());best=None
 for a,b in itertools.combinations(t,2):
  if np.linalg.norm(S[a[0]]['C']-S[b[0]]['C'])<8:continue
  P=solve([a,b])
  if P is None or not(-700<P[0]<150 and -8<P[1]<180 and -1000<P[2]<1500):continue
  e=err(P,t);k=e<2.8;score=(int(k.sum()),-float(np.median(e[k])) if k.any() else -1e3)
  if best is None or score>best[0]:best=(score,k)
 if best is None or best[0][0]<2:return None
 t=[a for a,k in zip(t,best[1]) if k];P=solve(t)
 if P is None or max(err(P,t))>3.5:return None
 return P,len(t),float(np.median(err(P,t)))
bf=cv2.BFMatcher(cv2.NORM_L2)
for name in ['walkway-2019-1','walkway-2019-2','customs-2024-2']:
 A=ImageOps.exif_transpose(Image.open(out/(name+'.jpg'))).convert('RGB');w0,h0=A.size;A=np.asarray(A.resize((1600,round(h0*1600/w0))));h,w=A.shape[:2];mask=np.ones((h,w),'u1')*255
 if 'walkway' in name:mask[int(.73*h):]=0
 else:mask[int(.88*h):]=0
 xy,D=feats(A,mask);tracks={}
 for i,q in enumerate(S):
  fw=bf.knnMatch(D,q['d'],k=2);bw=bf.knnMatch(q['d'],D,k=2)
  back={m[0].queryIdx:m[0].trainIdx for m in bw if len(m)==2 and m[0].distance<.86*m[1].distance}
  for m in fw:
   if len(m)!=2:continue
   a,b=m
   if a.distance<.86*b.distance and back.get(a.trainIdx)==a.queryIdx:tracks.setdefault(a.queryIdx,[]).append((i,a.trainIdx))
 rows=[]
 for i,t in tracks.items():
  if len(t)<2:continue
  a=tri(t)
  if a:rows.append((i,*a))
 print(name,'tracks',len(rows),flush=True)
 rep={'source':name,'3DMatches':len(rows),'selected':False,'limits':'Public source at different date; feature-level reserved split, not whole-photo test. Full production projection not attempted.'}
 if len(rows)<12:
  (out/(name+'-westcal-public.json')).write_text(json.dumps(rep,indent=2));continue
 X=np.array([a[1] for a in rows]);UV=np.array([xy[a[0]] for a in rows]);idx=np.array([a[0] for a in rows]);tr=idx%5!=0;te=~tr;cx=w/2;cy=h/2
 def K(f):return np.array([[f,0,cx],[0,f,cy],[0,0,1.]])
 def project(v,ids):
  R=cv2.Rodrigues(v[:3])[0];P=(X[ids]-v[3:6])@R.T;return P[:,:2]/np.maximum(P[:,2:],.01)*np.exp(v[6])+[cx,cy]
 def plaus(C):
  return E[0,0]-10<C[2]<E[-1,0]+10 and abs(C[0]-pathx(C[2]))<8 and .4<C[1]-gy(C[0],C[2])<3.5
 best=None
 for foc in (np.linspace(.60*w,.74*w,9) if 'walkway' in name else np.linspace(.50*w,1.4*w,15)):
  ok,rv,tv,inl=cv2.solvePnPRansac(X[tr],UV[tr],K(foc),None,iterationsCount=1500,reprojectionError=8,confidence=.995,flags=cv2.SOLVEPNP_EPNP)
  if not ok or inl is None or len(inl)<8:continue
  C=-cv2.Rodrigues(rv)[0].T@tv.ravel();score=(int(plaus(C)),len(inl))
  if best is None or score>best[0]:best=(score,np.r_[rv.ravel(),C,np.log(foc)],np.flatnonzero(tr)[inl.ravel()])
 if best:
  _,v,ids=best
  def residual(v):
   a=(project(v,ids)-UV[ids]).ravel();C=v[3:6];off=C[0]-pathx(C[2]);height=C[1]-gy(C[0],C[2])
   return np.r_[a,10*max(0,abs(off)-6),10*(height-1.65),10*max(0,E[0,0]-C[2]),10*max(0,C[2]-E[-1,0])]
  fit=least_squares(residual,v,loss='huber',f_scale=3,max_nfev=160);v=fit.x;pred=project(v,np.arange(len(X)));e=np.linalg.norm(pred-UV,axis=1);C=v[3:6];foc=np.exp(v[6])
  rep.update(trainingInliers=int(((e<8)&tr).sum()),reservedFeatures=int(te.sum()),reservedBelow12px=int(((e<12)&te).sum()),reservedMedianPx=float(np.median(e[te])) if te.any() else None,promenadePlausible=bool(plaus(C)),estimatedEyeHeightM=float(C[1]-gy(C[0],C[2])),lateralFromCaptureM=float(C[0]-pathx(C[2])),potentialCandidate=bool(plaus(C) and ((e<8)&tr).sum()>=12 and te.sum()>=4 and np.median(e[te])<8))
  (out/(name+'-westcal-private.json')).write_text(json.dumps(dict(rep,C=C.tolist(),R=cv2.Rodrigues(v[:3])[0].tolist(),K=K(foc).tolist(),size=[w,h],worldPoints=X.tolist(),features=UV.tolist(),errors=e.tolist(),training=tr.tolist()),indent=2))
  for xy0,pr,err0 in zip(UV,pred,e):
   if err0<30:
    cv2.circle(A,tuple(np.round(xy0).astype(int)),3,(0,255,0) if err0<8 else (255,255,0),1);cv2.line(A,tuple(np.round(xy0).astype(int)),tuple(np.round(pr).astype(int)),(255,220,0),1)
  Image.fromarray(A).save(out/(name+'-westcal-overlay-private.jpg'),quality=90)
 (out/(name+'-westcal-public.json')).write_text(json.dumps(rep,indent=2));print(rep,flush=True)

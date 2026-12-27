"""Cross-time localization of real night photos with calibrated dusk panorama tracks.
Private inputs and feature correspondences stay local. Export only aggregate pose evidence.
Night photos 1103424,1195599,1356157,1114101 are appearance development; 8125033,
1383524 are reserved appearance evaluation, allowed independent pose calibration only.
No fit to rendered pixels.
"""
from pathlib import Path
import json,numpy as np,cv2,time,itertools,warnings
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
cv2.setNumThreads(2)
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-night-calibrated-1934';O.mkdir(exist_ok=True)
S=J/'signal-day-night-source-audit-1689/acquired-lighting-private';P=J/'original-panoramas-1497'
cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=D['C'];R=D['R']
xx=[];yy=[]
for i,q in enumerate(cam):
 p=P/f"{q['id']}-metadata-private.json"
 if p.exists():
  ll=json.load(open(p))['metadata']['computed_geometry']['coordinates'];xx.append([ll[0]-121.488,ll[1]-31.235,1]);yy.append(C[i,[0,2]])
X=np.asarray(xx);Y=np.asarray(yy);geo=np.linalg.lstsq(X,Y,rcond=None)[0];geoerr=np.linalg.norm(X@geo-Y,axis=1)
# Common wide north-facing training projection; actual ray directions retained.
W,H,F=1400,1000,720.;f=np.array([-.27,.025,-.962]);f/=np.linalg.norm(f);right=np.cross(f,[0.,1,0]);right/=np.linalg.norm(right);up=np.cross(right,f)
x,y=np.meshgrid(np.arange(W),np.arange(H));ray=f+(x[...,None]-(W-1)/2)*right/F-(y[...,None]-(H-1)/2)*up/F;ray/=np.linalg.norm(ray,axis=-1)[...,None]
sift=cv2.SIFT_create(nfeatures=4200,contrastThreshold=.014,edgeThreshold=14);clahe=cv2.createCLAHE(clipLimit=2.3,tileGridSize=(8,8))
def features(im):
 g=clahe.apply(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY));k,d=sift.detectAndCompute(g,None);return np.array([p.pt for p in k]),d
refs={}
for i in [38,43,47,50,53,56,59,62,65,68]:
 p=P/f"{cam[i]['id']}.jpg"
 if not p.exists():continue
 loc=ray@R[i];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1))
 # Downsample original to 3840x1920 for stable SIFT and memory, source geometry unchanged.
 with Image.open(p)as img:
  img.thumbnail((3840,1920));a=np.asarray(img.convert('RGB'));hh,ww=a.shape[:2]
 px=th/(2*np.pi)*ww-.5;py=(.5-el/np.pi)*hh-.5
 z=np.stack([map_coordinates(a[:,:,k],(py,px),order=1,mode='wrap')for k in range(3)],-1)
 q,desc=features(z);refs[i]=(q,desc);Image.fromarray(z).save(O/f'dusk-reference-{i}-private.jpg',quality=88)
 print('dusk',i,len(q),flush=True)
def unit(p):
 v=f+(p[0]-(W-1)/2)*right/F-(p[1]-(H-1)/2)*up/F
 return v/np.linalg.norm(v)
def project(i,T):
 d=T-C[i];depth=d@f
 return np.array([(W-1)/2+F*(d@right)/depth,(H-1)/2-F*(d@up)/depth]),depth
def tri(obs):
 best=None
 for aa,bb in itertools.combinations(obs,2):
  if np.linalg.norm(C[aa[0]]-C[bb[0]])<4:continue
  rs=[unit(aa[1]),unit(bb[1])];Q=[np.eye(3)-np.outer(v,v)for v in rs];A=sum(Q);b=Q[0]@C[aa[0]]+Q[1]@C[bb[0]]
  if np.linalg.cond(A)>1e6:continue
  T=np.linalg.solve(A,b)
  if T[1]<1 or T[1]>550 or np.linalg.norm(T[[0,2]]-C[aa[0]][[0,2]])>2000:continue
  es=[];ins=[]
  for i,p in obs:
   p0,z=project(i,T);e=np.linalg.norm(p0-p)
   if z>8 and e<4:ins.append((i,p));es.append(e)
  if len(ins)<3:continue
  span=np.max(np.linalg.norm(C[[i for i,p in ins]][:,None]-C[[i for i,p in ins]][None,:],axis=-1))
  if span<8:continue
  score=(len(ins),-float(np.median(es)))
  if best is None or score>best[0]:best=(score,ins)
 if best is None:return None
 ins=best[1];Q=[np.eye(3)-np.outer(unit(p),unit(p))for i,p in ins];T=np.linalg.solve(sum(Q),sum(a@C[i]for a,(i,p)in zip(Q,ins)))
 es=[np.linalg.norm(project(i,T)[0]-p)for i,p in ins]
 if max(es)>5 or np.median(es)>2.7:return None
 return T,len(ins),float(np.median(es))
raw=json.load(open(S/'api-acquisition-private.json'));NW,NH=1200,900;matcher=cv2.BFMatcher(cv2.NORM_L2);rng=np.random.default_rng(1934)
out=[]
for item in raw['verified']:
 if item['group']!='night':continue
 name=item['file'];m=item['metadata'];id=str(m['id']);role='reserve appearance'if id in ['812503328459109','1383524103208155']else 'training appearance'
 ll=m['computed_geometry']['coordinates'];gps=np.array([ll[0]-121.488,ll[1]-31.235,1])@geo
 im=np.asarray(Image.open(S/name).convert('RGB').resize((NW,NH),Image.Resampling.LANCZOS));kp,desc=features(im);tracks={}
 for i,(q,dsc)in refs.items():
  a=matcher.knnMatch(desc,dsc,k=2);b=matcher.knnMatch(dsc,desc,k=1);reverse={x[0].queryIdx:x[0].trainIdx for x in b if x}
  n=0
  for v in a:
   if len(v)<2:continue
   x,y=v
   if x.distance>.82*y.distance or reverse.get(x.trainIdx)!=x.queryIdx:continue
   p=kp[x.queryIdx];q0=q[x.trainIdx]
   # Static upper image only: exclude most people, paving, water.
   if not (.06*NH<p[1]<.53*NH and .04*H<q0[1]<.67*H):continue
   tracks.setdefault(x.queryIdx,[]).append((i,q0));n+=1
  print(name,i,n,flush=True)
 pts=[];uv=[];support=[]
 for j,obs in tracks.items():
  if len(obs)<3:continue
  v=tri(obs)
  if v is None:continue
  pts.append(v[0]);uv.append(kp[j]);support.append(v[1:])
 X3=np.asarray(pts,dtype=np.float64);U=np.asarray(uv,dtype=np.float64);rec={'file':name,'role':role,'approxGPSXZ':gps.tolist(),'matchedStaticTriangulated':len(X3),'status':'unqualified'}
 if len(X3)<12:out.append(rec);print(rec,flush=True);continue
 # Separate reserved night landmark observations before fitting pose.
 order=rng.permutation(len(X3));test=order[:max(3,len(order)//5)];train=order[len(test):]
 best=None
 for fc in [570,650,740,830,930,1040,1160,1300,1450]:
  K=np.array([[fc,0,(NW-1)/2],[0,fc,(NH-1)/2],[0,0,1.]],float)
  ok,rv,tv,ins=cv2.solvePnPRansac(X3[train],U[train],K,None,iterationsCount=1800,reprojectionError=6.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
  if not ok or ins is None or len(ins)<8:continue
  rot=cv2.Rodrigues(rv)[0];cc=(-rot.T@tv).ravel();delta=np.linalg.norm(cc[[0,2]]-gps)
  if delta>20 or not -12<cc[1]<12:continue
  score=len(ins)-.25*delta
  if best is None or score>best[0]:best=(score,fc,rv.ravel(),tv.ravel(),train[ins.ravel()])
 if best is None:out.append(rec);print(rec,flush=True);continue
 _,fc,rv,tv,ins=best
 def proj(p,ids):
  k=np.exp(p[-1]);K=np.array([[k,0,(NW-1)/2],[0,k,(NH-1)/2],[0,0,1.]],float)
  return cv2.projectPoints(X3[ids],p[:3],p[3:6],K,None)[0].reshape(-1,2)
 def resid(p):
  rot=cv2.Rodrigues(p[:3])[0];cc=-rot.T@p[3:6]
  return np.r_[(proj(p,ins)-U[ins]).ravel(),(cc[[0,2]]-gps)*.65]
 fit=least_squares(resid,np.r_[rv,tv,np.log(fc)],loss='soft_l1',f_scale=2.5,max_nfev=150)
 p=fit.x;rot=cv2.Rodrigues(p[:3])[0];cc=-rot.T@p[3:6];forward=rot[2];trainerr=np.linalg.norm(proj(p,ins)-U[ins],axis=1);testerr=np.linalg.norm(proj(p,test)-U[test],axis=1);focal=float(np.exp(p[-1]))
 rec.update({'fitInliers':len(ins),'reservedLandmarks':len(test),'fitMedianPx':float(np.median(trainerr)),'reservedMedianPxUnfiltered':float(np.median(testerr)),'reservedUnder6Px':int((testerr<6).sum()),'focalAt1200':focal,'cameraCentreXYZ':cc.tolist(),'forwardXYZ':forward.tolist(),'rotationWorldToCamera':rot.tolist(),'gpsDifferenceM':float(np.linalg.norm(cc[[0,2]]-gps))})
 rec['status']='qualified candidate' if len(ins)>=10 and (testerr<6).sum()>=3 and np.median(trainerr)<3.5 and rec['gpsDifferenceM']<12 and 480<focal<1800 and -10<cc[1]<8 else 'unqualified'
 np.savez_compressed(O/f'{id}-matches-private.npz',X=X3,U=U,train=ins,test=test,fit=p)
 out.append(rec);print(json.dumps(rec),flush=True)
 (O/'night-camera-calibration-public.json').write_text(json.dumps({'limits':'Cross-time SIFT static upper-image correspondences and multiview Dusk triangulation. Separate reserve landmarks not used in fit. Night appearance reserve color not used for scene material fitting. GPS anchors and focal estimated, source camera geometry candidate not survey. Unqualified fits rejected.','gpsTrainingPositions':len(Y),'gpsMapMedianM':float(np.median(geoerr)),'duskReferenceRows':list(refs),'results':out},indent=2))
(O/'night-camera-calibration-public.json').write_text(json.dumps({'limits':'Cross-time SIFT static upper-image correspondences and multiview Dusk triangulation. Separate reserve landmarks not used in fit. Night appearance reserve color not used for scene material fitting. GPS anchors and focal estimated, source camera geometry candidate not survey. Unqualified fits rejected.','gpsTrainingPositions':len(Y),'gpsMapMedianM':float(np.median(geoerr)),'duskReferenceRows':list(refs),'results':out},indent=2))
print('completed',len(out))

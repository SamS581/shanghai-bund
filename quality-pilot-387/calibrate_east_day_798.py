"""Calibrate open-licensed daytime photographs by matching actual native dusk
training source facades. Triangulate 3D feature tracks using only the known
training camera rays, then robust PnP with held-out feature residuals.
No user or whole-photo holdout data enters training. Reject failed poses."""
import cv2,numpy as np,json,math,itertools
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
from scipy.optimize import least_squares
cv2.setNumThreads(1);p=Path('quality-pilot-387');root=p/'day-east-798';r=p/'skyline-route-525';sources=json.load(open(r/'manifest-private.json'))['sources'];sources=sorted(sources,key=lambda q:q['C'][2])
chosen=[]
for z in np.linspace(-195,285,16):
 q=min(sources,key=lambda v:abs(v['C'][2]-z))
 if q not in chosen:chosen.append(q)
sift=cv2.SIFT_create(nfeatures=4500,contrastThreshold=.014,edgeThreshold=15)
def feats(A,mask=None):
 g=cv2.cvtColor(A,cv2.COLOR_RGB2GRAY);g=cv2.createCLAHE(clipLimit=2.,tileGridSize=(12,8)).apply(g);k,d=sift.detectAndCompute(g,mask);d=np.sqrt(d/np.maximum(d.sum(1,keepdims=True),1e-8));return np.array([a.pt for a in k]),d
# Alternate independent training geometry derived from already calibrated
# owner-supplied daytime photos rather than lighting-mismatched dusk views.
from scipy.spatial.transform import Rotation
S=[];droot=Path('private-day-wide-306');manifest=json.load(open(droot/'manifest.json'))
for q in manifest['views']:
 if q['role']!='train' or q.get('provenance')!='owner':continue
 A=np.array(Image.open(droot/'train/images'/q['name']).convert('RGB'));h,w=A.shape[:2];scale=1500/w;B=cv2.resize(A,(1500,int(round(h*scale))))
 mask=np.array(Image.open(droot/'train/masks'/(Path(q['name']).stem+'.png')).convert('L'));mask=cv2.resize(mask,(B.shape[1],B.shape[0]),interpolation=cv2.INTER_NEAREST);mask=(mask>127).astype('u1')*255
 xy,desc=feats(B,mask);xy/=scale
 qw,qx,qy,qz=q['quatWXYZ'];R=Rotation.from_quat([qx,qy,qz,qw]).as_matrix();K=np.asarray(q['K']);ray=np.c_[(xy[:,0]-K[0,2])/K[0,0],(xy[:,1]-K[1,2])/K[1,1],np.ones(len(xy))]@R;ray/=np.linalg.norm(ray,axis=1,keepdims=True)
 S.append({'q':{'C':q['cameraWorldM']},'xy':xy,'d':desc,'ray':ray,'R':R,'K':K})
 print('day training source',len(S),round(q['cameraWorldM'][2],1),len(xy),flush=True)
def triangulate(track):
 def calc(t):
  A=np.zeros((3,3));b=np.zeros(3)
  for k,j in t:
   q=S[k];u=q['ray'][j];N=np.eye(3)-np.outer(u,u);A+=N;b+=N@q['q']['C']
  try:P=np.linalg.solve(A,b)
  except np.linalg.LinAlgError:return None
  return P
 def err(P,t):
  E=[]
  for k,j in t:
   q=S[k];v=(P-np.array(q['q']['C']))@q['R'].T
   if v[2]<100:E.append(1e3);continue
   K=q['K'];xy=np.array([K[0,0]*v[0]/v[2]+K[0,2],K[1,1]*v[1]/v[2]+K[1,2]]);E.append(np.linalg.norm(xy-q['xy'][j]))
  return np.array(E)
 best=None
 for a,b in itertools.combinations(track,2):
  if abs(S[a[0]]['q']['C'][2]-S[b[0]]['q']['C'][2])<50:continue
  P=calc([a,b])
  if P is None or not (350<P[0]<2400 and -600<P[2]<1100 and -30<P[1]<660):continue
  E=err(P,track);keep=E<3.5
  score=(int(keep.sum()),-float(np.median(E[keep])) if keep.any() else -1000)
  if best is None or score>best[0]:best=(score,keep)
 if best is None or best[0][0]<2:return None
 t=[v for v,k in zip(track,best[1]) if k];P=calc(t);E=err(P,t)
 if np.max(E)>4 or P[0]<350 or P[0]>2400:return None
 return P,len(t),float(np.median(E))
bf=cv2.BFMatcher(cv2.NORM_L2)
for filename,eq in [('supanut-2025-native',42.)]:
 A=np.array(ImageOps.exif_transpose(Image.open(root/(filename+'.jpg'))).convert('RGB'));h,w=A.shape[:2];scale=2000/w;B=cv2.resize(A,(1600,int(round(h*scale))));H,W=B.shape[:2];mask=np.ones((H,W),'u1')*255;mask[int(H*.94):]=0
 xy,D=feats(B,mask);tracks={}
 for k,q in enumerate(S):
  fw=bf.knnMatch(D,q['d'],k=2);bw=bf.knnMatch(q['d'],D,k=2);back={m[0].queryIdx:m[0].trainIdx for m in bw if len(m)==2 and m[0].distance<.86*m[1].distance};count=0
  for m in fw:
   if len(m)!=2:continue
   a,b=m
   if a.distance<.86*b.distance and back.get(a.trainIdx)==a.queryIdx:tracks.setdefault(a.queryIdx,[]).append((k,a.trainIdx));count+=1
  print(filename,'source',k,count,flush=True)
 rows=[]
 for i,t in tracks.items():
  if len(t)<2:continue
  a=triangulate(t)
  if a:rows.append((i,*a))
 print(filename,'3D matches',len(rows),flush=True)
 if len(rows)<12:
  (root/(filename+'-daycalibration-public.json')).write_text(json.dumps({'file':filename,'3DMatches':len(rows),'selected':False,'reason':'Insufficient multi-view features'},indent=2));continue
 X=np.asarray([a[1] for a in rows],float);u=np.asarray([xy[a[0]] for a in rows],float);idx=np.array([a[0] for a in rows]);train=idx%5!=0;test=~train;cx=W/2;cy=H/2
 def K(f):return np.array([[f,0,cx],[0,f,cy],[0,0,1.]])
 best=None
 for f in np.linspace(W*.55,W*1.35,17):
  ok,rv,tv,inl=cv2.solvePnPRansac(X[train],u[train],K(f),None,iterationsCount=2500,reprojectionError=8,confidence=.995,flags=cv2.SOLVEPNP_EPNP)
  if not ok or inl is None or len(inl)<8:continue
  R0=cv2.Rodrigues(rv)[0];C0=-R0.T@tv.ravel();valid=(-40<C0[0]<120 and -15<C0[1]<20 and -320<C0[2]<420)
  score=(int(valid),len(inl))
  if best is None or score>best[0]:best=(score,float(f),rv.ravel(),tv.ravel(),np.flatnonzero(train)[inl.ravel()])
 if best is None:
  (root/(filename+'-daycalibration-public.json')).write_text(json.dumps({'file':filename,'3DMatches':len(rows),'selected':False,'reason':'PnP failed'},indent=2));continue
 _,f,rv,tv,inl=best
 def residual(v,ids):
  R=cv2.Rodrigues(v[:3])[0];C=v[3:6];pos=(X[ids]-C)@R.T;uv=pos[:,:2]/np.maximum(pos[:,2:3],.01)*np.exp(v[6])+[cx,cy];return (uv-u[ids]).ravel()
 C=-cv2.Rodrigues(rv)[0].T@tv;B0=np.r_[rv,C,np.log(f)]
 fit=least_squares(lambda b:residual(b,inl),B0,loss='huber',f_scale=3.,max_nfev=120)
 b=fit.x;Rc=cv2.Rodrigues(b[:3])[0];C=b[3:6];f=np.exp(b[6]);errs=np.linalg.norm(residual(b,np.arange(len(X))).reshape(-1,2),axis=1)
 keep=errs<8;reserved=errs[test];accepted=bool((-40<C[0]<120 and -15<C[1]<20 and -320<C[2]<420) and W*.5<f<W*1.5 and keep.sum()>=12 and (reserved<12).sum()>=3)
 rep={'file':filename,'3DMatches':len(rows),'trainingInliers':int((keep&train).sum()),'reservedFeatures':int(test.sum()),'reservedInliersBelow12Px':int((reserved<12).sum()),'reservedMedianPx':float(np.median(reserved)) if len(reserved) else None,'trainingMedianInlierPx':float(np.median(errs[keep&train])) if (keep&train).any() else None,'selected':accepted,'limits':'Feature-level reserved test inside newly calibrated image, not whole-photo independence; geometry based on already calibrated daytime training photo track triangulation. Must validate projected scene before selection.'}
 (root/(filename+'-daycalibration-public.json')).write_text(json.dumps(rep,indent=2));(root/(filename+'-daycalibration-private.json')).write_text(json.dumps(dict(rep,C=C.tolist(),R=Rc.tolist(),K=K(f).tolist(),size=[W,H],features=u.tolist(),errors=errs.tolist()),indent=2));print(rep,flush=True)
 P=(X-C)@Rc.T;pred=P[:,:2]/np.maximum(P[:,2:3],.01)*f+[cx,cy];img=Image.fromarray(B);d=ImageDraw.Draw(img)
 for a,q,e in zip(u,pred,errs):
  if e>30:continue
  col='lime' if e<8 else 'yellow';d.line((a[0],a[1],q[0],q[1]),fill=col,width=2);d.ellipse((a[0]-3,a[1]-3,a[0]+3,a[1]+3),outline=col,width=2)
 img.thumbnail((1200,1200));img.save(root/(filename+'-daycalibration-overlay-private.jpg'),quality=91)

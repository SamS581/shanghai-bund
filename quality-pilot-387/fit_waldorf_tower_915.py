"""Training-only feature tracks of actual modern Waldorf Astoria tower.
Fit 2 separate nearly vertical planes from native calibrated views;
reserve one entire training photograph for geometry checks. No colors
from independent full-panorama holdouts."""
from pathlib import Path
import cv2,numpy as np,json
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
cv2.setNumThreads(1);d=Path('quality-pilot-387/south-context-tower-914')
M={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']}
polys={
'left':{160:[(463,282),(592,250),(592,491),(464,486)],180:[(450,280),(601,243),(602,475),(448,480)],199:[(452,275),(613,235),(613,502),(451,484)],220:[(434,275),(630,228),(632,489),(436,464)],244:[(404,273),(641,213),(646,435),(409,417)],260:[(398,261),(658,202),(659,412),(398,408)],278:[(438,230),(680,181),(680,357),(484,375)]},
'right':{160:[(600,250),(726,278),(731,465),(602,491)],180:[(607,245),(743,273),(747,471),(609,470)],199:[(620,236),(759,265),(764,455),(620,489)],220:[(638,229),(770,257),(775,502),(638,505)],244:[(653,214),(779,253),(789,474),(653,438)],260:[(667,202),(790,243),(796,444),(667,424)],278:[(687,184),(807,229),(813,383),(687,354)]}}
sift=cv2.SIFT_create(nfeatures=4000,contrastThreshold=.008,edgeThreshold=12)
def ray(k,uv):
 q=M[k];v=np.asarray(q['rotationWorldToCamera']).T@np.r_[(np.array(uv)-np.array(q['imageSize'])/2)/q['focalPx'],1];return np.array(q['cameraWorldM']),v/np.linalg.norm(v)
def project(k,X):
 q=M[k];v=(X-q['cameraWorldM'])@np.array(q['rotationWorldToCamera']).T;return v[:2]/v[2]*q['focalPx']+np.array(q['imageSize'])/2
results={};alltracks={}
for face,poly in polys.items():
 D={};P={}
 for k,ps in poly.items():
  im=cv2.imread(str(d/f'view-{k}.jpg'));a=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);mask=np.zeros(a.shape,'u1');cv2.fillPoly(mask,[np.array(ps,'i4')],255)
  kpt,des=sift.detectAndCompute(a,mask);D[k]=des;P[k]=np.array([x.pt for x in kpt],np.float32)
 ref=244;reserve=278;matcher=cv2.BFMatcher();tracks={};stats={}
 for k in poly:
  if k==ref or D[k] is None or len(D[k])<2:continue
  pairs=[x for x,y in matcher.knnMatch(D[ref],D[k],k=2) if x.distance<.79*y.distance]
  if len(pairs)<8:continue
  A=np.float32([P[ref][q.queryIdx] for q in pairs]);B=np.float32([P[k][q.trainIdx] for q in pairs]);H,mask=cv2.findHomography(A,B,cv2.RANSAC,2.2,maxIters=8000,confidence=.995)
  if H is None:continue
  ok=mask.ravel()>0
  for j,q in enumerate(pairs):
   if ok[j]:tracks.setdefault(q.queryIdx,{ref:P[ref][q.queryIdx]}).update({k:P[k][q.trainIdx]})
  stats[k]=[len(pairs),int(ok.sum())]
 rows=[]
 for tr in tracks.values():
  ks=[k for k in tr if k!=reserve]
  if len(ks)<3:continue
  A=np.zeros((3,3));b=np.zeros(3)
  for k in ks:
   C,v=ray(k,tr[k]);Q=np.eye(3)-np.outer(v,v);A+=Q;b+=Q@C
  X=np.linalg.lstsq(A,b,rcond=None)[0];X=least_squares(lambda X:np.concatenate([project(k,X)-tr[k] for k in ks]),X,loss='soft_l1',f_scale=1.5).x
  er=np.array([np.linalg.norm(project(k,X)-tr[k]) for k in ks])
  if np.median(er)<2.2 and np.max(er)<5.0 and -120<X[0]<-25 and 18<X[1]<110 and 410<X[2]<530:rows.append({'X':X,'support':len(ks),'error':float(np.median(er)),'reserve':float(np.linalg.norm(project(reserve,X)-tr[reserve])) if reserve in tr else None})
 print(face,'matches',stats,'tracks',len(rows),flush=True)
 if len(rows)<8:continue
 X=np.array([r['X'] for r in rows]);xz=X[:,[0,2]];rng=np.random.default_rng(915);best=None
 for j in range(1800):
  a,b=rng.choice(len(X),2,replace=False);v=xz[b]-xz[a]
  if np.linalg.norm(v)<3:continue
  n=np.array([v[1],-v[0]])/np.linalg.norm(v);e=np.abs((xz-xz[a])@n);ok=e<.85
  if best is None or ok.sum()>best.sum():best=ok
 if best is None or best.sum()<6:continue
 C=np.median(xz[best],axis=0);_,_,vv=np.linalg.svd(xz[best]-C,full_matrices=False);n=vv[-1];cam=np.array(M[ref]['cameraWorldM'])[[0,2]]
 n*=np.sign(n@(cam-C));t=np.array([n[1],-n[0]]);e=np.abs((xz-C)@n);ok=e<.95
 rs=[r['reserve'] for i,r in enumerate(rows) if ok[i] and r['reserve'] is not None]
 results[face]={'featureStats':stats,'triangulatedTracks':len(X),'planeInliers':int(ok.sum()),'medianReprojectionPx':float(np.median([r['error'] for i,r in enumerate(rows) if ok[i]])),'planeMedianResidualM':float(np.median(e[ok])),'reservedTrainingView':reserve,'reserveMatchedTracks':len(rs),'reserveMedianPx':float(np.median(rs)) if rs else None,'planeCenterXZ':C.tolist(),'normalXZ':n.tolist(),'alongAxisXZ':t.tolist(),'alongRangeObservedM':np.percentile((xz[ok]-C)@t,[0,100]).tolist(),'heightRangeObservedM':np.percentile(X[ok,1],[0,100]).tolist()}
 alltracks[face]=(X,ok);print(results[face],flush=True)
rep={'faces':results,'limits':'Sparse training-only facade shape measurements, approximate actual wall surfaces; no whole-photo holdout colors used.'}
(d/'planes-915-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(d/'tracks-915-private.npz',**{k:v[0][v[1]] for k,v in alltracks.items()})
out=Image.new('RGB',(1536,1500),'#222222');g=ImageDraw.Draw(out)
for i,k in enumerate([199,220,244,260,278,160]):
 im=Image.open(d/f'view-{k}.jpg');dd=ImageDraw.Draw(im)
 for face,(X,ok) in alltracks.items():
  for q in X[ok]:
   u,v=project(k,q);dd.ellipse((u-2,v-2,u+2,v+2),fill='lime' if face=='left' else 'cyan')
 im=im.crop((250,80,900,560)).resize((768,450));x=i%2*768;y=i//2*500;out.paste(im,(x,y+25));g.text((x+4,y+4),str(k)+(' RESERVED' if k==278 else ' TRAIN'),fill='white')
out.save(d/'planes-915-proof-private.jpg',quality=94)

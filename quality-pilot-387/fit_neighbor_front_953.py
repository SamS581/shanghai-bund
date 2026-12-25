"""Bund Center neighboring tower robust source-trained calibrated façade plane with automatic SIFT
tracks on real stone/window details. Hold one entire training view out
for source reprojection; independent whole-photo holdouts not consumed."""
from pathlib import Path
import cv2,numpy as np,json
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
cv2.setNumThreads(1);d=Path('quality-pilot-387/bund-center-neighbor-952')
M={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']}
# Front rectangles, stable upper three floors; exclude side, street, trees, domes.
polys={160: [(487, 356), (574, 353), (573, 390), (571, 550), (488, 530)], 175: [(485, 357), (575, 354), (574, 389), (570, 535), (491, 529)], 183: [(487, 357), (575, 354), (573, 388), (570, 540), (487, 536)], 199: [(482, 355), (576, 352), (573, 387), (572, 548), (481, 535)], 220: [(480, 354), (575, 351), (573, 385), (570, 489), (530, 488), (500, 428), (481, 425)], 235: [(481, 355), (575, 350), (573, 386), (572, 429), (524, 438), (480, 440)], 245: [(478, 354), (575, 350), (572, 388), (570, 435), (482, 432)], 260: [(479, 350), (575, 349), (572, 385), (560, 399), (510, 402), (484, 426)], 275: [(477, 349), (575, 348), (571, 385), (573, 480), (475, 480)], 292: [(476, 348), (575, 348), (571, 384), (575, 481), (474, 481)]}
sift=cv2.SIFT_create(nfeatures=3500,contrastThreshold=.009,edgeThreshold=16)
D={};P={}
for k,poly in polys.items():
 im=cv2.imread(str(d/f'view-{k}.jpg'));a=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);mask=np.zeros(a.shape,'u1');cv2.fillPoly(mask,[np.array(poly,'i4')],255)
 q,des=sift.detectAndCompute(a,mask);D[k]=des;P[k]=np.array([x.pt for x in q],np.float32)
 print(k,len(q),flush=True)
ref=199;reserve=220;matcher=cv2.BFMatcher();tracks={};stats={};Hmap={}
for k in polys:
 if k==ref:continue
 pairs=matcher.knnMatch(D[ref],D[k],k=2);pairs=[x for x,y in pairs if x.distance<.80*y.distance]
 if len(pairs)<6:continue
 A=np.float32([P[ref][q.queryIdx] for q in pairs]);B=np.float32([P[k][q.trainIdx] for q in pairs]);H,mask=cv2.findHomography(A,B,cv2.RANSAC,2.1,maxIters=8000,confidence=.995)
 if H is None:continue
 ok=mask.ravel()>0;Hmap[k]=H
 for j,q in enumerate(pairs):
  if ok[j]:tracks.setdefault(q.queryIdx,{ref:P[ref][q.queryIdx]}).update({k:P[k][q.trainIdx]})
 stats[k]={'ratioMatches':len(pairs),'planeMatches':int(ok.sum())}
def ray(k,uv):
 q=M[k];v=np.asarray(q['rotationWorldToCamera']).T@np.r_[(np.array(uv)-np.array(q['imageSize'])/2)/q['focalPx'],1];return np.array(q['cameraWorldM']),v/np.linalg.norm(v)
def project(k,X):
 q=M[k];v=(X-q['cameraWorldM'])@np.array(q['rotationWorldToCamera']).T;return v[:2]/v[2]*q['focalPx']+np.array(q['imageSize'])/2
rows=[]
for i,tr in tracks.items():
 ks=[k for k in tr if k!=reserve]
 if len(ks)<3:continue
 A=np.zeros((3,3));b=np.zeros(3)
 for k in ks:
  C,v=ray(k,tr[k]);Q=np.eye(3)-np.outer(v,v);A+=Q;b+=Q@C
 X=np.linalg.lstsq(A,b,rcond=None)[0];fit=least_squares(lambda X:np.concatenate([project(k,X)-tr[k] for k in ks]),X,loss='soft_l1',f_scale=1.5).x
 er=np.array([np.linalg.norm(project(k,fit)-tr[k]) for k in ks])
 if np.median(er)<2.1 and np.max(er)<5.0 and -205<fit[0]<-135 and 45<fit[1]<75 and 345<fit[2]<410:
  rows.append({'X':fit,'support':len(ks),'error':float(np.median(er)),'reserve':float(np.linalg.norm(project(reserve,fit)-tr[reserve])) if reserve in tr else None})
print('stats',stats,'tracks',len(rows),flush=True)
if len(rows)<6:raise RuntimeError('insufficient matches, use manual')
X=np.array([r['X'] for r in rows]);xz=X[:,[0,2]];rng=np.random.default_rng(904);best=None
for j in range(1800):
 a,b=rng.choice(len(X),2,replace=False);v=xz[b]-xz[a]
 if np.linalg.norm(v)<3:continue
 n=np.array([v[1],-v[0]])/np.linalg.norm(v);n*=np.sign(n[0])
 if n[0]<.6:continue
 e=np.abs((xz-xz[a])@n);ok=e<2.0
 if best is None or ok.sum()>best.sum():best=ok
assert best is not None and best.sum()>=6
C=np.median(xz[best],axis=0);_,_,vv=np.linalg.svd(xz[best]-C,full_matrices=False);n=vv[-1];n*=np.sign(n[0]);t=np.array([n[1],-n[0]]);e=np.abs((xz-C)@n);ok=e<2.5
rs=[r['reserve'] for i,r in enumerate(rows) if ok[i] and r['reserve'] is not None]
rep={'trainingFeatureStats':stats,'triangulatedTracks':len(X),'planeInliers':int(ok.sum()),'medianReprojectionPx':float(np.median([r['error'] for i,r in enumerate(rows) if ok[i]])),'planeMedianResidualM':float(np.median(e[ok])),'reservedTrainingView':reserve,'reserveMatchedTracks':len(rs),'reserveMedianPx':float(np.median(rs)) if rs else None,'frontPlaneCenterXZ':C.tolist(),'eastNormalXZ':n.tolist(),'alongAxisXZ':t.tolist(),'limits':'Plane inferred from robust calibrated native training feature tracks, possible relief depth; physical façade remains to be validated. Whole-photo holdouts excluded.'}
(d/'neighbor-front-953-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(d/'neighbor-front-953-tracks-private.npz',positions=X,planeInliers=ok);print(rep)
out=Image.new('RGB',(1536,1500),'#111111');g=ImageDraw.Draw(out)
for i,k in enumerate([160,175,199,220,275,292]):
 im=Image.open(d/f'view-{k}.jpg');dd=ImageDraw.Draw(im)
 for q in X[ok]:
  a=project(k,q);dd.ellipse((a[0]-3,a[1]-3,a[0]+3,a[1]+3),fill='lime')
 im=im.crop((max(0,int(min(x[0] for x in polys[k])-30)),300,min(1152,int(max(x[0] for x in polys[k])+30)),540)).resize((768,445));x=i%2*768;y=i//2*500;out.paste(im,(x,y+25));g.text((x+4,y+4),str(k)+(' RESERVED' if k==reserve else ' TRAIN'),fill='white')
out.save(d/'neighbor-front-953-proof-private.jpg',quality=94)

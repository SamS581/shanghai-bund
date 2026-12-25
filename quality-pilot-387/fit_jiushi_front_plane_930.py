"""Jiushi rear building robust source-trained calibrated façade plane with automatic SIFT
tracks on real stone/window details. Hold one entire training view out
for source reprojection; independent whole-photo holdouts not consumed."""
from pathlib import Path
import cv2,numpy as np,json
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
cv2.setNumThreads(1);d=Path('quality-pilot-387/hsbc-south-flank-903')
M={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']}
# Front rectangles, stable upper three floors; exclude side, street, trees, domes.
polys={244:[(480,192),(610,198),(588,232),(540,262),(480,284)],256:[(380,188),(616,207),(580,250),(514,275),(380,303)],268:[(302,187),(593,220),(578,254),(507,276),(384,318),(302,330)],280:[(242,183),(537,221),(535,257),(435,291),(340,329),(242,340)],292:[(177,183),(466,221),(466,292),(380,312),(251,346),(177,350)],305:[(161,178),(451,221),(450,290),(355,312),(235,344),(161,348)]}
sift=cv2.SIFT_create(nfeatures=3500,contrastThreshold=.009,edgeThreshold=16)
D={};P={}
for k,poly in polys.items():
 im=cv2.imread(str(d/f'view-{k}.jpg'));a=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);mask=np.zeros(a.shape,'u1');cv2.fillPoly(mask,[np.array(poly,'i4')],255)
 q,des=sift.detectAndCompute(a,mask);D[k]=des;P[k]=np.array([x.pt for x in q],np.float32)
 print(k,len(q),flush=True)
ref=280;reserve=305;matcher=cv2.BFMatcher();tracks={};stats={};Hmap={}
for k in polys:
 if k==ref:continue
 pairs=matcher.knnMatch(D[ref],D[k],k=2);pairs=[x for x,y in pairs if x.distance<.80*y.distance]
 if len(pairs)<8:continue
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
 if np.median(er)<2.1 and np.max(er)<5.0 and -310<fit[0]<-190 and 30<fit[1]<85 and 120<fit[2]<250:
  rows.append({'X':fit,'support':len(ks),'error':float(np.median(er)),'reserve':float(np.linalg.norm(project(reserve,fit)-tr[reserve])) if reserve in tr else None})
print('stats',stats,'tracks',len(rows),flush=True)
if len(rows)<8:raise RuntimeError('insufficient matches, use manual')
X=np.array([r['X'] for r in rows]);xz=X[:,[0,2]];rng=np.random.default_rng(904);best=None
for j in range(1800):
 a,b=rng.choice(len(X),2,replace=False);v=xz[b]-xz[a]
 if np.linalg.norm(v)<3:continue
 n=np.array([v[1],-v[0]])/np.linalg.norm(v);n*=np.sign(n[0])
 if n[0]<.65:continue
 e=np.abs((xz-xz[a])@n);ok=e<2.0
 if best is None or ok.sum()>best.sum():best=ok
assert best is not None and best.sum()>=6
C=np.median(xz[best],axis=0);_,_,vv=np.linalg.svd(xz[best]-C,full_matrices=False);n=vv[-1];n*=np.sign(n[0]);t=np.array([n[1],-n[0]]);e=np.abs((xz-C)@n);ok=e<2.5
rs=[r['reserve'] for i,r in enumerate(rows) if ok[i] and r['reserve'] is not None]
rep={'trainingFeatureStats':stats,'triangulatedTracks':len(X),'planeInliers':int(ok.sum()),'medianReprojectionPx':float(np.median([r['error'] for i,r in enumerate(rows) if ok[i]])),'planeMedianResidualM':float(np.median(e[ok])),'reservedTrainingView':reserve,'reserveMatchedTracks':len(rs),'reserveMedianPx':float(np.median(rs)) if rs else None,'frontPlaneCenterXZ':C.tolist(),'eastNormalXZ':n.tolist(),'alongAxisXZ':t.tolist(),'limits':'Plane inferred from robust calibrated native training feature tracks, possible relief depth; physical façade remains to be validated. Whole-photo holdouts excluded.'}
(d/'jiushi-plane-930-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(d/'jiushi-tracks-930-private.npz',positions=X,planeInliers=ok);print(rep)
out=Image.new('RGB',(1536,1500),'#111111');g=ImageDraw.Draw(out)
for i,k in enumerate([244,256,268,280,292,305]):
 im=Image.open(d/f'view-{k}.jpg');dd=ImageDraw.Draw(im)
 for q in X[ok]:
  a=project(k,q);dd.ellipse((a[0]-3,a[1]-3,a[0]+3,a[1]+3),fill='lime')
 im=im.crop((max(0,int(min(x[0] for x in polys[k])-30)),145,min(1152,int(max(x[0] for x in polys[k])+30)),405)).resize((768,445));x=i%2*768;y=i//2*500;out.paste(im,(x,y+25));g.text((x+4,y+4),str(k)+(' RESERVED' if k==reserve else ' TRAIN'),fill='white')
out.save(d/'jiushi-plane-930-proof-private.jpg',quality=94)

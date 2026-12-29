"""Recover calibrated left-bank skyline feature tracks in narrow native training
crops. Multi-view reprojection and leave-one-camera-out checks; no reserve
images enter matching or fitting."""
import json,numpy as np,cv2,io,zipfile
from pathlib import Path
from PIL import Image
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C=json.load(open(R/'original-corridor-middle-left-wide-native-train-cameras-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);P=json.loads(zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip').read('poses.json'))['poses'];cv2.setNumThreads(1);sift=cv2.SIFT_create(nfeatures=4200,contrastThreshold=.010,edgeThreshold=10);data=[]
for q in C:
 row=q['row'];assert q['part']=='train';im=cv2.imread(str(R/f'original-corridor-middle-left-wide-native-{row}-train-source-private.jpg'));mask=cv2.imread(str(R/f'original-corridor-middle-left-wide-native-{row}-train-mask-private.png'),cv2.IMREAD_GRAYSCALE);assert mask.shape==im.shape[:2]
 # Source sky region excluded by SIFT contrast. Lower water/crowds excluded.
 k,d=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),mask);px=np.array([v.pt for v in k]);ray=np.c_[(px-np.array(q['principal']))/q['focalPx'],np.ones(len(px))]@np.asarray(q['cameraFrame'])@B.T;ray/=np.linalg.norm(ray,axis=1,keepdims=True);o=B@np.asarray(q['cameraLocalM']);data.append((q,px,d,ray,o))
print('features',sum(len(q[1])for q in data),'training',len(data),flush=True)
bf=cv2.BFMatcher(cv2.NORM_L2);parent={};sets={}
def root(k):
 if k not in parent:parent[k]=k;sets[k]={k[0]:k[1]}
 while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
 return k
def union(a,b):
 a=root(a);b=root(b)
 if a==b:return
 if set(sets[a])&set(sets[b]):return
 if len(sets[a])<len(sets[b]):a,b=b,a
 parent[b]=a;sets[a].update(sets.pop(b))
def proj(w,j):
 q,px,d,ray,o=data[j];v=(w-o)@B@np.asarray(q['cameraFrame']).T;return np.asarray(q['principal'])+q['focalPx']*v[:2]/v[2],v[2]
n=0;good=[]
for i in range(len(data)):
 for j in range(i+1,len(data)):
  q,pa,da,ra,a=data[i];z,pb,db,rb,b=data[j];v=b-a
  if np.linalg.norm(v)<25:continue
  fw=bf.knnMatch(da,db,k=2);bw=bf.knnMatch(db,da,k=2);reverse={x.queryIdx:x.trainIdx for x,y in bw if x.distance<.79*y.distance}
  for x,y in fw:
   if x.distance>=.79*y.distance or reverse.get(x.trainIdx)!=x.queryIdx:continue
   n+=1;k=x.queryIdx;l=x.trainIdx;u=ra[k];w=rb[l];dot=u@w;den=1-dot*dot
   if den<.00002:continue
   t=(u@v-dot*(w@v))/den;s=(dot*(u@v)-w@v)/den
   if not 120<t<3500 or not 120<s<3500:continue
   p0=a+t*u;p1=b+s*w;mid=(p0+p1)*.5
   if np.linalg.norm(p0-p1)>max(1.0,.003*min(t,s)):continue
   e=max(np.linalg.norm(proj(mid,i)[0]-pa[k]),np.linalg.norm(proj(mid,j)[0]-pb[l]))
   if e<2.0:good.append((e,x.distance,i,k,j,l))
for e,dist,i,k,j,l in sorted(good):union((i,k),(j,l))
def linear(m):
 o=np.array([data[i][4]for i,k in m]);d=np.array([data[i][3][k]for i,k in m]);A=np.eye(3)[None]-d[:,:,None]*d[:,None,:];return np.linalg.solve(A.sum(0),np.einsum('nij,nj->i',A,o))
out=[]
for obs in sets.values():
 if len(obs)<3:continue
 m=list(obs.items())
 try:w=linear(m)
 except np.linalg.LinAlgError:continue
 def residual(p):return np.concatenate([proj(p,j)[0]-data[j][1][k]for j,k in m])
 r=least_squares(residual,w,loss='soft_l1',f_scale=1.5);w=r.x;e=np.linalg.norm(residual(w).reshape(-1,2),axis=1)
 if np.median(e)>1.6 or max(e)>4.0:continue
 depth=[proj(w,j)[1]for j,k in m];rng=np.linalg.norm(w-data[m[0][0]][4])
 if min(depth)<90 or not 130<rng<3400:continue
 loo=[]
 for k,(i,j) in enumerate(m):
  try:p=linear(m[:k]+m[k+1:]);loo.append(float(np.linalg.norm(proj(p,i)[0]-data[i][1][j])))
  except np.linalg.LinAlgError:loo.append(1000.)
 if np.median(loo)>2.5 or max(loo)>10.:continue
 out.append(dict(world=w.tolist(),obs=[dict(row=data[i][0]['row'],pixel=data[i][1][k].tolist())for i,k in m],medianPx=float(np.median(e)),leaveOneMedianPx=float(np.median(loo)),rangeM=float(rng)))
(R/'original-corridor-middle-left-wide-native-tracks-private.json').write_text(json.dumps(out,separators=(',',':')));print('reciprocal',n,'geometry qualified',len(good),'tracks',len(out),'median pixel',float(np.median([q['medianPx']for q in out])) if out else None,flush=True)

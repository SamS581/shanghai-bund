"""Refine three visually distinct warm fixture groups using small white-hot source cores.
Discard illuminated foliage, red traffic, building reflections and duplicated tracks.
Approximate lamp positions as training-only, not measured night photometry.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image
import cv2
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-forward-source-1868';O=J/'signal-roadside-light-tracks-1922';R=json.load(open(O/'roadside-light-tracks-public.json'));cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']}
def frame(i):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);return C,f,r,u,q
def ray(i,p):
 C,f,r,u,q=frame(i);d=f+(p[0]-(q['W']-1)/2)*r/q['F']-(p[1]-(q['H']-1)/2)*u/q['F'];return d/np.linalg.norm(d)
def project(i,X):
 C,f,r,u,q=frame(i);d=X-C;z=d@f;return np.array([(q['W']-1)/2+q['F']*(d@r)/z,(q['H']-1)/2-q['F']*(d@u)/z])
def tri(marks):
 ids=list(marks);cs=np.array([frame(i)[0]for i in ids]);ds=np.array([ray(i,marks[i])for i in ids]);A=np.eye(3)[None]-ds[:,:,None]*ds[:,None,:];x=np.linalg.lstsq(A.sum(0),(A@cs[:,:,None]).sum(0).ravel(),rcond=None)[0];err=np.array([np.linalg.norm(project(i,x)-marks[i])for i in ids]);return x,err
groups=[[0,3,8],[1,5,6,9],[2]];out=[]
for k,group in enumerate(groups):
 m={}
 for ix in group:
  for i,p in R['tracks'][ix]['trainingMarks'].items():m.setdefault(int(i),[]).append(p)
 picks={}
 for i,pts in m.items():
  seed=np.median(pts,axis=0);a=np.asarray(Image.open(A/f'{i}-source-private.png').convert('RGB'),float)/255
  x0=max(0,int(seed[0])-24);x1=min(a.shape[1],int(seed[0])+25);y0=max(0,int(seed[1])-24);y1=min(a.shape[0],int(seed[1])+25)
  patch=a[y0:y1,x0:x1];r,g,b=patch.transpose(2,0,1);m0=(r>.93)&(g>.80)&(b>.56)&(b<g+.14)&(r>g*.98)
  N,l,stats,cent=cv2.connectedComponentsWithStats(m0.astype(np.uint8),8);options=[]
  for q in range(1,N):
   if not 2<=stats[q,4]<=180:continue
   p=cent[q]+[x0,y0];dist=np.linalg.norm(p-seed);pix=patch[l==q];score=float(np.mean(pix)*np.sqrt(stats[q,4])/(1+.08*dist));options.append((score,p))
  if options:picks[i]=max(options,key=lambda q:q[0])[1]
 if len(picks)<3:out.append({'group':k,'status':'insufficient white-hot cores','picks':{str(i):p.tolist()for i,p in picks.items()}});continue
 # Refit and remove at most two inconsistent marks using training data, not reserves.
 import itertools
 best=None
 for n in range(len(picks),2,-1):
  for ids in itertools.combinations(picks,n):
   mm={i:picks[i]for i in ids};X,e=tri(mm)
   if X[1]<-.5 or X[1]>12 or e.max()>3.5 or np.median(e)>2.3:continue
   span=max(np.linalg.norm(frame(i)[0]-frame(j)[0])for i in ids for j in ids)
   if span<10:continue
   score=(n,-float(np.median(e)))
   if best is None or score>best[0]:best=(score,X,e,mm,span)
  if best:break
 if best:
  _,X,e,mm,span=best;out.append({'group':k,'status':'candidate core','XYZ':X.tolist(),'views':len(mm),'medianErrPx':float(np.median(e)),'maxErrPx':float(e.max()),'spanM':float(span),'marks':{str(i):p.tolist()for i,p in mm.items()}})
 else:out.append({'group':k,'status':'inconsistent cores; do not promote','picks':{str(i):p.tolist()for i,p in picks.items()}})
(O/'roadside-refined-cores-public.json').write_text(json.dumps({'limits':'Visual clustering of 10 bright tracks into three approximate source lamp groups; true fixture cores may be hidden by foliage, no absolute photometry or exact survey. Reject inconsistent groups.','groups':out},indent=2));print(json.dumps(out,indent=2))

"""Multi-view static façade feature triangulation (only training images, no held-out texture colors)."""
from pathlib import Path
from itertools import combinations
import json,numpy as np,cv2
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-south-guangming-1768';O=J/'signal-guangming-shaft-1778';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(D/'guangming-context-public.json'))['views']};cams.update({q['row']:q for q in json.load(open(O/'shaft-training-extra-public.json'))['views']});train=[59,63,67,71,73,74,75,77,81,83,84,86];reserve=[62,69,70];feat={};basis={}
cv2.setNumThreads(2);sift=cv2.SIFT_create(nfeatures=6500,contrastThreshold=.012,edgeThreshold=12)
for i in train:
 q=cams[i];c=np.asarray(q['C']);f=np.asarray(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);basis[i]=(c,f,r,u)
 src=D/f'source{i}-guangming-private.jpg';src=src if src.exists()else O/src.name;im=cv2.imread(str(src));gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);mask=np.zeros(gray.shape,np.uint8);mask[245:660,390:695]=255
 kp,des=sift.detectAndCompute(gray,mask);p=np.array([k.pt for k in kp]);ray=f+(p[:,0]-(q['W']-1)/2)[:,None]*r/q['F']-(p[:,1]-(q['H']-1)/2)[:,None]*u/q['F'];ray/=np.linalg.norm(ray,axis=1)[:,None];feat[i]=(p,des,ray)
 print(i,len(p),flush=True)
def project(i,P):
 q=cams[i];c,f,r,u=basis[i];v=np.asarray(P)-c;z=v@f;return np.stack([(q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z],-1)
def tri(nodes):
 A=np.zeros((3,3));b=np.zeros(3)
 for i,k in nodes:
  c=basis[i][0];r=feat[i][2][k];m=np.eye(3)-np.outer(r,r);A+=m;b+=m@c
 try:p=np.linalg.solve(A,b)
 except np.linalg.LinAlgError:return None
 if not(130<p[0]<200 and 25<p[1]<150 and 602<p[2]<666):return None
 errs=np.array([np.linalg.norm(project(i,p)-feat[i][0][k])for i,k in nodes])
 if max(errs)>3.3:return None
 return p,errs
bf=cv2.BFMatcher(cv2.NORM_L2);edges=[];paircounts={}
# Pair matches geometry-constrained descriptor ratio on both directions. Mutual consistency and multi-camera checks reject repetitive-window ambiguities.
for i,j in combinations(train,2):
 if np.linalg.norm(basis[i][0]-basis[j][0])<5:continue
 a,b=feat[i][1],feat[j][1];m=bf.knnMatch(a,b,k=12);n=bf.knnMatch(b,a,k=12)
 def choose(cands,i,j):
  out={}
  for cand in cands:
   good=[]
   for x in cand:
    if x.distance>350:continue
    nodes=[(i,x.queryIdx),(j,x.trainIdx)]
    if tri(nodes) is not None:good.append(x)
   if not good:continue
   x=good[0]
   if len(good)>1 and x.distance>=.78*good[1].distance:continue
   if len(good)==1 and x.distance>250:continue
   out[x.queryIdx]=(x.trainIdx,float(x.distance/(good[1].distance+1e-12))if len(good)>1 else .8)
  return out
 forward=choose(m,i,j);rev=choose(n,j,i);count=0
 for qi,(tj,score)in forward.items():
  if rev.get(tj,(-1,))[0]!=qi:continue
  edges.append((score,[(i,qi),(j,tj)]));count+=1
 paircounts[f'{i}-{j}']=count
# Merge shortest descriptor edges into distinct-source tracks with geometry checked at each merge.
parent={};groups={}
def root(n):
 if n not in parent:parent[n]=n;groups[n]={n}
 while parent[n]!=n:n=parent[n]
 return n
for score,nodes in sorted(edges):
 a,b=map(root,nodes)
 if a==b:continue
 g=groups[a]|groups[b]
 if len(set(i for i,k in g))!=len(g):continue
 if tri(g) is None:continue
 parent[b]=a;groups[a]=g;del groups[b]
records=[]
for g in groups.values():
 if len(g)<3:continue
 z=tri(g)
 if z is None:continue
 p,err=z;records.append({'worldXYZ':p.tolist(),'observations':[{'row':int(i),'uv':feat[i][0][k].tolist()}for i,k in sorted(g)],'medianReprojectionPx':float(np.median(err)),'baselineM':float(max(np.linalg.norm(basis[i][0]-basis[j][0])for (i,k),(j,l) in combinations(g,2)))})
P=np.asarray([r['worldXYZ']for r in records]);np.savez_compressed(O/'shaft-triangulated-private.npz',xyz=P)
(O/'shaft-tracks-public.json').write_text(json.dumps({'limits':'Static feature tracks from seven training cameras only; source RGB and descriptors excluded. Bounded spatial volume; repetitive windows may still cause false matches, so robust plane consensus is required.','trainRows':train,'untouchedLocalReserveRows':reserve,'pairCounts':paircounts,'tracks':len(records),'medianTrackErrorPx':float(np.median([r['medianReprojectionPx']for r in records]))if records else None,'records':records},indent=2));print('tracks',len(records),'pairs',paircounts)

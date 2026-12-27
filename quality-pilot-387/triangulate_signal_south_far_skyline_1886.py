"""Long-baseline static feature reconstruction of the distal skyline visible from the Bund.
Use only far-bank training photos, calibrated rays, and positive-depth multi-view tracks."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-south-far-source-1885';O=J/'signal-south-far-tracks-1886';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(A/'south-far-cameras-public.json'))['views']};train=[i for i,q in cams.items()if q['role']=='training']
def frame(i):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);return C,f,r,u,q
frames={i:frame(i)for i in cams}
def ray(i,xy):
 C,f,r,u,q=frames[i];d=f+(xy[0]-(q['W']-1)/2)*r/q['F']-(xy[1]-(q['H']-1)/2)*u/q['F'];return C,d/np.linalg.norm(d)
def proj(i,p):
 C,f,r,u,q=frames[i];v=p-C;z=v@f;return np.array([(q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z])
def solve(obs):
 T=[];u=[]
 for i,xy in obs:
  C,v=ray(i,xy);m=np.eye(3)-np.outer(v,v);T.append(m);u.append(m@C)
 return np.linalg.lstsq(sum(T),sum(u),rcond=None)[0]
def inCorr(p):return 430<p[0]<2800 and 250<p[2]<2600 and -2<p[1]<360
def errors(obs,p):return np.array([np.linalg.norm(proj(i,p)-xy)for i,xy in obs])
def validDepth(obs,p):return all(200<np.linalg.norm(p-ray(i,xy)[0])<3300 and ((p-ray(i,xy)[0])@ray(i,xy)[1])>0 for i,xy in obs)
sift=cv2.SIFT_create(nfeatures=12000,contrastThreshold=.0025,edgeThreshold=12);keys={};desc={};ims={};stats={}
for i in train:
 im=np.asarray(Image.open(A/f'{i}-source-private.png').convert('RGB'));ims[i]=im
 # Distal tower band; exclude promenade, vessel, near street and sky. Keypoint filter later removes residual foreground.
 mask=np.zeros(im.shape[:2],np.uint8);mask[145:407,:975]=255
 gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY);gray=cv2.createCLAHE(clipLimit=2.5,tileGridSize=(12,8)).apply(gray)
 kk,dd=sift.detectAndCompute(gray,mask);keys[i]=np.array([x.pt for x in kk]);desc[i]=dd;stats[str(i)]=len(kk);print(i,len(kk),flush=True)
bf=cv2.BFMatcher(cv2.NORM_L2);edges=[]
for ai,i in enumerate(train):
 for j in train[ai+1:]:
  if desc[i] is None or desc[j] is None:continue
  baseline=np.linalg.norm(frames[i][0]-frames[j][0])
  if baseline<12:continue
  fw=bf.knnMatch(desc[i],desc[j],k=2);bw=bf.knnMatch(desc[j],desc[i],k=2);reverse={m.queryIdx:m.trainIdx for m,n in bw if m.distance<.78*n.distance}
  pairN=0
  for m,nn in fw:
   if m.distance>=.78*nn.distance or reverse.get(m.trainIdx)!=m.queryIdx:continue
   xi,xj=keys[i][m.queryIdx],keys[j][m.trainIdx];C1,d1=ray(i,xi);C2,d2=ray(j,xj);angle=np.degrees(np.arccos(np.clip(d1@d2,-1,1)))
   if angle<.60:continue
   obs=[(i,xi),(j,xj)];p=solve(obs);e=errors(obs,p)
   if not inCorr(p) or not validDepth(obs,p) or e.max()>2.6:continue
   edges.append((float(e.mean()+.002*m.distance),(i,m.queryIdx),(j,m.trainIdx)));pairN+=1
  print(i,j,pairN,flush=True)
par={};members={}
def root(x):
 par.setdefault(x,x);members.setdefault(x,{x})
 if par[x]!=x:par[x]=root(par[x])
 return par[x]
for _,a,b in sorted(edges):
 ra,rb=root(a),root(b)
 if ra==rb:continue
 ma,mb=members[ra],members[rb]
 if {i for i,_ in ma}&{i for i,_ in mb}:continue
 par[rb]=ra;members[ra]=ma|mb
P=[];E=[];N=[];C=[];BS=[];obslist=[]
for r,ms in members.items():
 if root(r)!=r or len(ms)<3:continue
 obs=[(i,keys[i][j])for i,j in sorted(ms)];p=solve(obs);e=errors(obs,p)
 centers=np.array([frames[i][0]for i,_ in obs]);baseline=float(max(np.linalg.norm(a-b)for k,a in enumerate(centers)for b in centers[k+1:]))
 if baseline<28 or not inCorr(p) or not validDepth(obs,p) or e.max()>3.8 or np.median(e)>2.0:continue
 C.append(np.median([ims[i][min(699,int(round(xy[1]))),min(1399,int(round(xy[0])))]for i,xy in obs],axis=0));P.append(p);E.append(e);N.append(len(obs));BS.append(baseline);obslist.append([[i,xy.tolist()]for i,xy in obs])
P=np.asarray(P).reshape(-1,3);C=np.asarray(C).reshape(-1,3);N=np.asarray(N);BS=np.asarray(BS)
np.savez_compressed(O/'south-far-tracks-private.npz',xyz=P,rgb=C,sourceCount=N,baselineM=BS)
(O/'south-far-observations-private.json').write_text(json.dumps(obslist))
rep={'limits':'SIFT feature tracks from source-only distal building band; positive depth, ≥3 unique views and ≥28m baseline, median≤2/max3.8px. Distal depth uncertain, no surveyed tower heights or full surfaces.','trainingRows':train,'featureStats':stats,'pairwiseConsistent':len(edges),'tracks':len(P),'medianReprojectionPx':float(np.median(np.concatenate(E)))if E else None,'baselineMedians':float(np.median(BS))if len(BS)else None,'boundsXYZ':[P.min(0).tolist(),P.max(0).tolist()]if len(P)else None}
(O/'south-far-tracks-public.json').write_text(json.dumps(rep,indent=2));print(rep)

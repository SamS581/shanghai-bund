"""Training-only feature tracks on visible Guangming podium. Robust 3-camera
triangulation with prior poses and architectural scene bounds. Reject foliage or
repeated-window mismatches. No source colors from reserved views."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-guangming-podium-support-1841';O=J/'signal-adjacent-construction-tracks-1846';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(A/'podium-support-cameras-public.json'))['views']};train=[59,63,67,73,77,81]
# Broad source-only manually selected visible architecture patches; occluded leaf regions excluded below.
polys={
59:[[(596,293),(628,265),(913,211),(930,420),(918,615),(604,615)]],
63:[[(624,263),(665,226),(1035,153),(1070,610),(1065,650),(618,642)]],
67:[[(686,234),(716,202),(1099,135),(1099,725),(710,708)]],
73:[[(811,211),(1099,187),(1099,680),(780,730)]],
77:[[(872,232),(1099,226),(1099,700),(820,690)]],
81:[[(880,261),(1099,285),(1099,720),(865,680)]]
}

def camera(q):
 C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);return C,f,r,u,q['W'],q['H'],q['F']
def rays(q,xy):
 C,f,r,u,W,H,F=camera(q);v=f+(xy[...,0,None]-(W-1)/2)*r/F-(xy[...,1,None]-(H-1)/2)*u/F
 return v/np.linalg.norm(v,axis=-1,keepdims=True)
def proj(q,P):
 C,f,r,u,W,H,F=camera(q);v=P-C;z=v@f;return np.stack([(W-1)/2+F*(v@r)/z,(H-1)/2-F*(v@u)/z],-1)
def tri(nodes):
 cs=np.array([camera(cams[row])[0]for row,k in nodes]);ds=np.array([rv[row][k]for row,k in nodes]);T=np.eye(3)[None,:,:]-ds[:,:,None]*ds[:,None,:];P=np.linalg.lstsq(T.sum(0),(T@cs[:,:,None]).sum(0).ravel(),rcond=None)[0]
 er=np.array([np.linalg.norm(proj(cams[row],P)-xy[row][k])for row,k in nodes]);depth=np.sum((P-cs)*ds,axis=1);return P,er,depth
def bounded(P):return 140<P[0]<195 and 565<P[2]<610 and -4.2<P[1]<36.5
S=cv2.SIFT_create(nfeatures=6000,contrastThreshold=.014,edgeThreshold=12);xy={};desc={};rv={};rgb={}
for i in train:
 im=np.asarray(Image.open(A/f'{i}-source-private.png').convert('RGB'));rgb[i]=im;mask=np.zeros(im.shape[:2],np.uint8)
 for poly in polys[i]:cv2.fillPoly(mask,[np.asarray(poly,np.int32)],255)
 x=im.astype(np.int16);green=(x[:,:,1]>x[:,:,0]+3)&(x[:,:,1]>x[:,:,2]+4)&(x.mean(2)<135)
 mask[cv2.dilate(green.astype(np.uint8),np.ones((7,7),np.uint8))>0]=0
 neutral=(x[:,:,2]>x[:,:,0]-14)&(x[:,:,1]>x[:,:,0]-13)&(x.mean(2)>57)&(x.mean(2)<225);mask[~neutral]=0
 kp,de=S.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),mask);xy[i]=np.array([k.pt for k in kp]);desc[i]=de;rv[i]=rays(cams[i],xy[i]);print(i,len(kp),flush=True)
bf=cv2.BFMatcher(cv2.NORM_L2);edges=[];paircounts=[]
for z,i in enumerate(train):
 for j in train[z+1:]:
  if np.linalg.norm(camera(cams[i])[0]-camera(cams[j])[0])<5:continue
  ab=bf.knnMatch(desc[i],desc[j],k=2);ba=bf.knnMatch(desc[j],desc[i],k=2);back={m.queryIdx:m.trainIdx for m,n in ba if m.distance<.82*n.distance};pairs=0
  for m,n in ab:
   if m.distance>=.82*n.distance or back.get(m.trainIdx)!=m.queryIdx:continue
   a=(i,m.queryIdx);b=(j,m.trainIdx);P,er,d=tri([a,b])
   if bounded(P) and max(er)<3.8 and min(d)>8:
    edges.append((float(max(er)),a,b));pairs+=1
  paircounts.append({'rows':[i,j],'acceptedPairs':pairs})
par={};members={}
def root(n):
 if n not in par:par[n]=n;members[n]={n}
 while par[n]!=n:n=par[n]
 return n
for _,a,b in sorted(edges):
 ra,rb=root(a),root(b)
 if ra==rb:continue
 union=members[ra]|members[rb]
 if len(set(r for r,k in union))<len(union):continue
 P,e,d=tri(sorted(union))
 if not bounded(P) or max(e)>4 or min(d)<8:continue
 par[rb]=ra;members[ra]=union;del members[rb]
tracks=[]
for ns in members.values():
 if len(ns)<3:continue
 ns=sorted(ns);P,e,d=tri(ns);cs=np.asarray([camera(cams[r])[0]for r,k in ns]);span=float(np.max(np.linalg.norm(cs[:,None]-cs[None,:],axis=2)))
 if span<10 or np.median(e)>2.0 or max(e)>4:continue
 cols=[rgb[r][round(xy[r][k,1]),round(xy[r][k,0])]for r,k in ns]
 tracks.append({'P':P.tolist(),'n':len(ns),'span':span,'reprojectionPx':e.tolist(),'observations':[(r,xy[r][k].tolist())for r,k in ns],'medianRGB':np.median(cols,axis=0).tolist()})
print('tracks',len(tracks),flush=True)
P=np.asarray([q['P']for q in tracks]);best=None
rng=np.random.default_rng(1846);ids=np.arange(len(P));n0=np.array([.742,-.671]);n0/=np.linalg.norm(n0)
# Robust facade-plane fit constrained to broad front orientation. No reserve fit.
if len(P)>2:
 for _ in range(2000):
  ia,ib=rng.choice(ids,2,replace=False);d=P[ib,[0,2]]-P[ia,[0,2]]
  if np.linalg.norm(d)<3:continue
  n=np.array([d[1],-d[0]])/np.linalg.norm(d);n=n if n@n0>0 else -n
  if n@n0<.94:continue
  c0=float(P[ia,[0,2]]@n);dist=P[:,[0,2]]@n-c0;ok=abs(dist)<.55
  score=int(ok.sum())
  if best is None or score>best[0]:best=(score,n,c0,ok)
if best:
 _,n,c0,ok=best;Q=P[ok][:,[0,2]];cen=Q.mean(0);_,_,vh=np.linalg.svd(Q-cen,full_matrices=False);nn=vh[-1];nn=nn if nn@n0>0 else -nn;ccc=float(np.median(Q@nn));d=P[:,[0,2]]@nn-ccc;ok=abs(d)<.55
 plane={'normalXZ':nn.tolist(),'c':ccc,'support':int(ok.sum()),'medianAbsResidualM':float(np.median(abs(d[ok]))),'Yspan':np.percentile(P[ok,1],[5,95]).tolist(),'worldBounds':[P[ok].min(0).tolist(),P[ok].max(0).tolist()]}
else:plane=None
(O/'construction-tracks-private.json').write_text(json.dumps(tracks,indent=2));np.savez_compressed(O/'construction-track-points-private.npz',P=P)
(O/'construction-track-public.json').write_text(json.dumps({'limits':'Training-only cloth facade feature tracks, occlusion/repeating seams may remain. RANSAC constrained to near roof-edge frontage orientation. No reserve used.','trainingRows':train,'paircounts':paircounts,'tracks':len(tracks),'medianTrackReprojectionPx':float(np.median([np.median(q['reprojectionPx'])for q in tracks]))if tracks else None,'plane':plane},indent=2));print(json.dumps(plane,indent=2))

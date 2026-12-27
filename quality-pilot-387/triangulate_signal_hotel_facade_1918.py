"""Training-only feature tracks on visible right hotel stone facade. Robust 3-camera
triangulation with prior poses and architectural scene bounds. Reject foliage or
repeated-window mismatches. No source colors from reserved views."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-forward-source-1868';O=J/'signal-hotel-facade-tracks-1918';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']};train=[60,63,65,67,71,73]
# Broad source-only manually selected visible architecture patches; occluded leaf regions excluded below.
polys={60:[[(885,95),(900,30),(930,0),(1099,0),(1099,255),(1020,273),(890,291)]],
63:[[(857,70),(872,22),(893,0),(1099,0),(1099,200),(1030,232),(865,250)]],
65:[[(857,48),(880,0),(1099,0),(1099,180),(1030,210),(868,233)]],
67:[[(878,0),(1099,0),(1099,147),(1034,166),(892,202)]],
71:[[(971,0),(1099,0),(1099,220),(1050,239),(977,222)]],
73:[[(998,0),(1099,0),(1099,167),(1002,170)]]}
assert all(cams[i]['role']=='training' for i in train)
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
def bounded(P):return 168<P[0]<260 and 638<P[2]<711 and 8<P[1]<90
S=cv2.SIFT_create(nfeatures=6000,contrastThreshold=.014,edgeThreshold=12);xy={};desc={};rv={};rgb={}
for i in train:
 im=np.asarray(Image.open(A/f'{i}-source-private.png').convert('RGB'));rgb[i]=im;mask=np.zeros(im.shape[:2],np.uint8)
 for poly in polys[i]:cv2.fillPoly(mask,[np.asarray(poly,np.int32)],255)
 x=im.astype(np.int16);green=(x[:,:,1]>x[:,:,0]+3)&(x[:,:,1]>x[:,:,2]+4)&(x.mean(2)<135)
 mask[cv2.dilate(green.astype(np.uint8),np.ones((7,7),np.uint8))>0]=0
 kp,de=S.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),mask);xy[i]=np.array([k.pt for k in kp]);desc[i]=de;rv[i]=rays(cams[i],xy[i]);print(i,len(kp),flush=True)
bf=cv2.BFMatcher(cv2.NORM_L2);edges=[];paircounts=[]
for z,i in enumerate(train):
 for j in train[z+1:]:
  if np.linalg.norm(camera(cams[i])[0]-camera(cams[j])[0])<5:continue
  ab=bf.knnMatch(desc[i],desc[j],k=2);ba=bf.knnMatch(desc[j],desc[i],k=2);back={m.queryIdx:m.trainIdx for m,n in ba if m.distance<.78*n.distance};pairs=0
  for m,n in ab:
   if m.distance>=.78*n.distance or back.get(m.trainIdx)!=m.queryIdx:continue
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
P=np.asarray([q['P']for q in tracks]);planes=[];rng=np.random.default_rng(1918)
# Robust vertical wall modes from source-only points below the observed roof. Require actual spatial spread.
eligible=np.nonzero((P[:,1]<90)&(P[:,1]>8))[0] if len(P) else np.array([],int)
remain=eligible.copy()
for k in range(5):
 if len(remain)<8:break
 best=None
 for it in range(2500):
  i,j=rng.choice(remain,2,replace=False);a,b=P[[i,j]][:,[0,2]];t=b-a;L=np.linalg.norm(t)
  if L<4:continue
  t/=L;n=np.array([-t[1],t[0]]);dist=(P[remain][:,[0,2]]-a)@n;sel=remain[np.abs(dist)<.65]
  if len(sel)<8:continue
  spread=np.ptp(P[sel][:,[0,2]]@t)
  if spread<9 or np.ptp(P[sel,1])<3:continue
  score=len(sel)+.09*spread
  if best is None or score>best[0]:best=(score,sel)
 if best is None:break
 sel=best[1];X=P[sel][:,[0,2]];centre=np.median(X,axis=0);U,S,V=np.linalg.svd(X-centre,full_matrices=False);t=V[0];n=V[1];dv=(P[remain][:,[0,2]]-centre)@n;sel=remain[abs(dv)<.75]
 coords=(P[sel][:,[0,2]]-centre)@t
 # Face normal toward median training camera.
 C=np.median([camera(cams[i])[0][[0,2]]for i in train],axis=0)
 if (C-centre)@n<0:n=-n
 dist=(P[sel][:,[0,2]]-centre)@n
 planes.append({'plane':k,'centreXZ':centre.tolist(),'alongXZ':t.tolist(),'facingXZ':n.tolist(),'support':len(sel),'alongRangeM':np.percentile(coords,[5,95]).tolist(),'heightRangeY':np.percentile(P[sel,1],[5,95]).tolist(),'medianAbsResidualM':float(np.median(abs(dist))),'trackIndices':sel.tolist()})
 remain=np.setdiff1d(remain,sel)
(O/'hotel-track-private.json').write_text(json.dumps(tracks,indent=2));np.savez_compressed(O/'hotel-track-points-private.npz',P=P)
(O/'hotel-track-public.json').write_text(json.dumps({'limits':'Training-only multiview static matches within building bounds; repeated windows and other nearby façade tracks may remain. Robust vertical plane hypotheses not survey.','trainingRows':train,'paircounts':paircounts,'tracks':len(tracks),'medianTrackReprojectionPx':float(np.median([np.median(q['reprojectionPx'])for q in tracks]))if tracks else None,'planes':planes},indent=2));print(json.dumps(planes,indent=2))

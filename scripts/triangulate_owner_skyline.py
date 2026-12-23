"""Multi-view sparse stereo from owner-authorized daytime skyline images.
Uses five independent iPhone captures and camera groups; known GPS origins,
fitted rotation and lens priors. Match static skyline, reject foreground.
Bundle-adjust orientations and points with fixed approximate GPS origins.
No personal photos/EXIF are written to the public outputs.
"""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('calibration',type=Path);p.add_argument('report',type=Path);p.add_argument('--plot',type=Path);a=p.parse_args()
cv2.setNumThreads(2)
cal=json.loads(a.calibration.read_text())['views'];v=[]
sift=cv2.SIFT_create(nfeatures=3500,contrastThreshold=.012)
# Wide sky/landmark region, excluding river/foreground. Y range based on
# the five reviewed source images, not inferred from generic segmentation.
limits={'IMG_4244':400,'IMG_4236':410,'IMG_4272':430,'IMG_4278':410,'IMG_4281':410}
for r in cal:
 f=next((a.prepared/'images').rglob(r['name']+'.jpg'));im=cv2.resize(cv2.imread(str(f)),(800,600),interpolation=cv2.INTER_AREA)
 mask=np.zeros((600,800),np.uint8);mask[100:limits[r['name']],:]=255
 keys,desc=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),mask)
 q=np.array([k.pt for k in keys]);v.append({'name':r['name'],'C':np.array(r['cameraLocalM']),'R':np.array(r['worldToCamera']),'f':r['focalPixels'],'k':r['radial'],'points':q,'desc':desc,'img':im})
def rays(i,ks):
 w=v[i];q=(w['points'][ks]-[400,300])/w['f'];x=q.copy()
 for _ in range(5):x=q/(1+w['k']*np.sum(x*x,axis=1)[:,None])
 d=np.column_stack((x,np.ones(len(x))))@w['R'];return d/np.linalg.norm(d,axis=1,keepdims=True)
def tri(obs):
 A=np.zeros((3,3));b=np.zeros(3)
 for i,k in obs:
  r=rays(i,[k])[0];M=np.eye(3)-np.outer(r,r);A+=M;b+=M@v[i]['C']
 if np.linalg.cond(A)>1e6:return None
 X=np.linalg.solve(A,b);return X
def project(i,X,delta=np.zeros(3)):
 w=v[i];q=(Rotation.from_rotvec(delta).as_matrix()@w['R']@(X-w['C']));xy=q[:2]/q[2];return np.array([400,300])+xy*w['f']*(1+w['k']*np.sum(xy*xy))
bf=cv2.BFMatcher();parent={};pairs=[]
def root(a):
 parent.setdefault(a,a)
 while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
 return a
def union(x,y):
 x,y=root(x),root(y)
 if x!=y:parent[y]=x
for i in range(len(v)):
 for j in range(i+1,len(v)):
  a1,b1=v[i],v[j]
  m={m.queryIdx:m.trainIdx for m,n in bf.knnMatch(a1['desc'],b1['desc'],k=2) if m.distance<.77*n.distance}
  n={m.queryIdx:m.trainIdx for m,n in bf.knnMatch(b1['desc'],a1['desc'],k=2) if m.distance<.77*n.distance}
  mutual=[(x,y) for x,y in m.items() if n.get(y)==x]
  accepted=0
  for x,y in mutual:
   obs=[(i,x),(j,y)];X=tri(obs)
   if X is None or not (250<X[0]<2500 and -650<X[2]<1400 and -20<X[1]<750):continue
   errs=[np.linalg.norm(project(k,X)-v[k]['points'][l]) for k,l in obs]
   if max(errs)<12:
    union((i,x),(j,y));accepted+=1
  pairs.append({'frames':[a1['name'],b1['name']],'reciprocal_matches':len(mutual),'geometric_candidates':accepted})
groups={}
for k in parent:groups.setdefault(root(k),[]).append(k)
tracks=[]
for obs in groups.values():
 if len(obs)<3 or len({x[0] for x in obs})!=len(obs):continue
 X=tri(obs)
 if X is None or not (250<X[0]<2500 and -650<X[2]<1400 and -20<X[1]<750):continue
 errs=[np.linalg.norm(project(i,X)-v[i]['points'][k]) for i,k in obs]
 if np.median(errs)<9 and max(errs)<18:tracks.append((obs,X))
print('pairs',pairs,'initial >=3-view tracks',len(tracks),flush=True)
if len(tracks)<8:
 a.report.write_text(json.dumps({'pairs':pairs,'acceptedTracks':len(tracks),'status':'insufficient initial tracks'},indent=2));raise SystemExit(0)
# Keep the reference rotation and GPS locations approximate but constrain
# rotation corrections to 2 degrees and use a robust 2px reprojection loss.
N=len(v);M=len(tracks);p0=np.r_[np.zeros(N*3),np.array([x for _,x in tracks]).ravel()]
obslist=[(j,i,k) for j,(obs,X) in enumerate(tracks) for i,k in obs]
def residual(p):
 d=p[:N*3].reshape(N,3);X=p[N*3:].reshape(M,3)
 values=[(project(i,X[j],d[i])-v[i]['points'][k]) for j,i,k in obslist]
 return np.r_[np.array(values).ravel(),(d/.015*2).ravel()]
jac=lil_matrix((2*len(obslist)+3*N,3*N+3*M),dtype=int)
for row,(j,i,k) in enumerate(obslist):
 jac[2*row:2*row+2,3*i:3*i+3]=1;jac[2*row:2*row+2,3*N+3*j:3*N+3*j+3]=1
for i in range(3*N):jac[2*len(obslist)+i,i]=1
lo=np.r_[np.full(3*N,-.035),np.tile([200,-25,-750],M)];hi=np.r_[np.full(3*N,.035),np.tile([2700,850,1600],M)]
fit=least_squares(residual,p0,jac_sparsity=jac.tocsr(),bounds=(lo,hi),loss='soft_l1',f_scale=2,max_nfev=50,verbose=0)
d=fit.x[:3*N].reshape(N,3);X=fit.x[3*N:].reshape(M,3);out=[]
for j,(obs,_) in enumerate(tracks):
 e=[float(np.linalg.norm(project(i,X[j],d[i])-v[i]['points'][k])) for i,k in obs]
 if max(e)<5:
  out.append({'xyz':X[j].tolist(),'errorsPx':e,'observations':[{'name':v[i]['name'],'pixel':v[i]['points'][k].tolist()} for i,k in obs]})
report={'source':'Owner-authorized 2025 photographs','pairs':pairs,'initialTracks':M,'acceptedTracks':len(out),'medianMaximumReprojectionPx':float(np.median([max(t['errorsPx']) for t in out])) if out else None,'cameraOrientationAdjustmentsDeg':np.degrees(np.linalg.norm(d,axis=1)).tolist(),'pointTracks':out,'limits':'Fixed approximate GPS origins, assumed camera elevations, bundle-adjusted orientations using matched 3D points. Internal reprojection agreement, not survey accuracy.'}
a.report.write_text(json.dumps(report,indent=2)+'\n')
print('accepted',len(out),'median max px',report['medianMaximumReprojectionPx'],'orientation adjustment deg',report['cameraOrientationAdjustmentsDeg'])
if a.plot:
 from PIL import Image,ImageDraw
 im=Image.new('RGB',(1600,1200),'#101824')
 for j,w in enumerate(v[:4]):
  q=Image.fromarray(cv2.cvtColor(w['img'],cv2.COLOR_BGR2RGB));draw=ImageDraw.Draw(q)
  for t in out:
   for o in t['observations']:
    if o['name']==w['name']:
     x,y=o['pixel'];draw.ellipse((x-3,y-3,x+3,y+3),fill='lime')
  draw.text((10,10),f"{w['name']}: multi-view skyline tracks",fill='white');im.paste(q,(j%2*800,j//2*600))
 im.thumbnail((1200,900));im.save(a.plot,quality=90)

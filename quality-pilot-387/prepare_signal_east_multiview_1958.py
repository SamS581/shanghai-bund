"""Prepare native calibrated east-facing photographic views and multi-view tracks.
Reserved rows 45, 60, 73, 85 are never used for calibration/triangulation.
No output includes source photography in public reports.
"""
import json,cv2,numpy as np
cv2.setNumThreads(6)
from pathlib import Path
J=Path('journey-expansion-1493'); O=J/'signal-east-multiview-1958';O.mkdir(exist_ok=True)
c=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'))
corrected=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');
for i,row in enumerate(c):row['C']=corrected['C'][i].tolist();row['R']=corrected['R'][i].tolist()
q=next(q for q in json.load(open(J/'signal-north-water-1951/water-extra-cameras-public.json')) if q['row']==45)
f=np.array(q['target'])-np.array(q['C']); f[1]=0;f/=np.linalg.norm(f)
# positive local horizontal right is cross(forward,up)
r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
W,H,F=2400,1400,1350.
# horizon is slightly below center, covering the skyline; keep river margin
cx,cy=W/2,H*.78
xx,yy=np.meshgrid((np.arange(W)+.5-cx)/F,(cy-np.arange(H)-.5)/F)
dirs=f[None,None,:]+xx[...,None]*r+yy[...,None]*u
dirs/=np.linalg.norm(dirs,axis=2)[...,None]
training=[44,47,50,53,56,59,62,65,68,71,74,77,80,83,86,88]
reserves=[45,60,73,85]
def crop(i):
 C=np.array(c[i]['C']);R=np.array(c[i]['R'])
 p=J/'original-panoramas-1497'/f"{c[i]['id']}.jpg"
 im=cv2.imread(str(p));assert im is not None
 L=dirs@R; a=np.arctan2(-L[...,0],L[...,2]);e=np.arcsin(np.clip(L[...,1],-1,1))
 x=((a/(2*np.pi)+.5)*im.shape[1]-.5).astype('float32');y=((.5-e/np.pi)*im.shape[0]-.5).astype('float32')
 out=cv2.remap(im,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 cv2.imwrite(str(O/f'view{i:02d}-private.jpg'),out,[cv2.IMWRITE_JPEG_QUALITY,96]);return out
for i in training+reserves:
 p=O/f'view{i:02d}-private.jpg'
 if not p.exists():crop(i)
# SIFT tracks (mask only in training source; no holdout pixels for fitting)
sift=cv2.SIFT_create(nfeatures=9000,contrastThreshold=.013,edgeThreshold=15)
data={}
for i in training:
 im=cv2.imread(str(O/f'view{i:02d}-private.jpg'));gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
 mask=np.zeros_like(gray);mask[100:int(cy+12),75:-75]=255
 kp,d=sift.detectAndCompute(gray,mask);data[i]=(np.array([k.pt for k in kp]),d)
K=np.array([[F,0,cx],[0,F,cy],[0,0,1.]])
# camera projection camera coordinates X=right Y=down Z=forward
A=np.stack([r,-u,f]); centers={i:np.array(c[i]['C']) for i in training}
bf=cv2.BFMatcher(cv2.NORM_L2)
def rays(p):return ((p[:,0]-cx)[:,None]*r/F+(cy-p[:,1])[:,None]*u/F+f)
rows=[];pairs=[];ks=[];pts=[]
for ii,i in enumerate(training):
 for j in training[ii+1:]:
  base=np.linalg.norm(centers[j]-centers[i])
  if not 22<base<125:continue
  p,d=data[i];p2,d2=data[j]
  matches=bf.knnMatch(d,d2,k=2);g=[(m.queryIdx,m.trainIdx) for m,n in matches if m.distance<.74*n.distance]
  if len(g)<10:continue
  a,b=np.array(g).T;x,y=p[a],p2[b];R1=rays(x);R2=rays(y)
  # use epipolar plane residual in pixels, independently known cameras
  n=np.cross(R1,centers[j]-centers[i]);err=np.abs(np.sum(R2*n,axis=1))/np.linalg.norm(n,axis=1)*F
  # triangulate in registered world frame
  P1=K@np.c_[A,-A@centers[i]];P2=K@np.c_[A,-A@centers[j]]
  X=cv2.triangulatePoints(P1,P2,x.T,y.T);X=(X[:3]/X[3]).T
  z=(X-centers[i])@f;z2=(X-centers[j])@f
  ok=(err<3.3)&(z>180)&(z<2600)&(z2>180)&(X[:,1]>-4)&(X[:,1]<680)
  rows.extend([(i,j,int(aa),int(bb)) for aa,bb in zip(a[ok],b[ok])]);pts.extend(X[ok]);ks.extend([list(ee) for ee in np.c_[x[ok],y[ok],err[ok]]])
  pairs.append({'rows':[i,j],'baseline':float(base),'ratioMatches':len(g),'calibratedMatches':int(ok.sum()),'medianEpipolarPixels':float(np.median(err[ok])) if ok.any() else None})
np.savez_compressed(O/'east-training-triangulation-private.npz',pairKeypoints=np.asarray(rows),world=np.asarray(pts),observations=np.asarray(ks),K=K,A=A)
rep={'trainingRows':training,'reserveRows':reserves,'dimensions':[W,H],'focalPixels':F,'pairs':pairs,'acceptedPairObservations':len(rows),'limits':'Calibrated pair triangulation only; sparse static skyline features not yet fused or validated against reserved photographs.'}
(O/'east-training-triangulation-public.json').write_text(json.dumps(rep,indent=2))
print('finished',len(rows),'pairs',len(pairs))

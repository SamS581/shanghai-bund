"""Coarse anonymous future-route visitor density from training-only source
semantic components. Temporary ray/estimated-ground projection is used only
to aggregate per 10m band; no individual positions or identities saved.
Create separate fictional static scenery locations with central path clear."""
import numpy as np,json,zipfile,io
from pathlib import Path
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C=np.array([q['cameraLocalM']for q in P])@B.T;ss=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,:2],axis=0),axis=-1))];T=np.roll(C,-3,axis=0)-np.roll(C,3,axis=0);T[:3]=C[3]-C[0];T[-3:]=C[-1]-C[-4];T=T[:,:2];T/=np.linalg.norm(T,axis=1)[:,None].clip(1e-8);U=np.stack([-T[:,1],T[:,0]],1);tree=cKDTree(C[:,:2]);s0=256.;end=ss[-1];bins=int(np.ceil((end-s0)/10));agg=[]
for i,q in enumerate(P):
 if q['role']!='train' or ss[i]<s0-25:continue
 L=np.asarray(Image.open(io.BytesIO(Z.read(f"train/{q['id']}-labels.png"))));h,w=L.shape;lab,n=ndimage.label(L==11);boxes=ndimage.find_objects(lab);count=np.zeros((bins,3),np.int32)
 for j,b in enumerate(boxes):
  if b is None:continue
  y,x=b;hh=y.stop-y.start;ww=x.stop-x.start
  if hh<5 or ww<2 or hh>h*.45:continue
  m=lab[b]==j+1
  if m.sum()<12:continue
  foot=np.where(m)[0].max();fx=np.median(np.where(m[foot])[0])+x.start+.5;fy=foot+y.start+.5;t=(fx/w-.5)*2*np.pi;e=(.5-fy/h)*np.pi;d=B@(np.array([-np.sin(t)*np.cos(e),np.sin(e),np.cos(t)*np.cos(e)])@np.array(q['rotationCameraToWorld']).T)
  if d[2]>=-.08:continue
  dist=-4.0/d[2]
  if not 2<dist<24:continue
  p=C[i]+d*dist;_,k=tree.query(p[:2]);off=(p[:2]-C[k,:2])@U[k]
  if not s0<=ss[k]<=end or abs(ss[k]-ss[i])>22 or not -4.1<off<5.2:continue
  j0=min(bins-1,int((ss[k]-s0)/10));band=0 if off< -1.7 else (2 if off>2.0 else 1);count[j0,band]+=1
 agg.append(count)
A=np.asarray(agg);stats=[];rng=np.random.default_rng(1229);placed=[];xy=[]
for j in range(bins):
 b=A[:,j,:];seen=b.sum(1)>0;med=np.median(b[seen],axis=0) if seen.any()else np.zeros(3);N=int(np.clip(round(med.sum()*1.7),0,20));a=s0+j*10+.6;c=min(s0+(j+1)*10-.6,end-.6);count=0
 stats.append(dict(segment=j,sourceViews=int(seen.sum()),medianComponents=med.tolist(),candidateCount=N))
 if c<=a:continue
 for t in range(600):
  if count>=N:break
  st=rng.uniform(a,c);p=np.array([np.interp(st,ss,C[:,k])for k in range(3)]);u=np.array([np.interp(st,ss,U[:,k])for k in range(2)]);u/=np.linalg.norm(u);band=int(rng.choice([0,1,2],p=(med+1)/(med.sum()+3)))
  if band==0:off=rng.uniform(-2.8,-1.7)
  elif band==2:off=rng.uniform(1.7,3.8)
  else:off=rng.choice([-1,1])*rng.uniform(.98,1.7)
  p[:2]+=u*off;p[2]-=4.
  if any(np.linalg.norm(q-p[:2])<.85 for q in xy):continue
  xy.append(p[:2].copy());count+=1;placed.append(dict(world=p.tolist(),station=float(st),lateralM=float(off),yaw=float(rng.uniform(-np.pi,np.pi)),scale=float(rng.uniform(.91,1.08)),prototypeIndex=int(rng.integers(0,127))))
(R/'original-corridor-future-visitor-density-private.json').write_text(json.dumps(dict(trainingViews=len(agg),segments=stats,limits='Coarse anonymous source component count, no identities/tracks; support not census.'),indent=2));(R/'original-corridor-future-visitor-layout-private.json').write_text(json.dumps(dict(placements=placed,limits='Fictional static crowd positions along inferred camera corridor; ground checks pending, not additional certified route.'),indent=2));print('source views',len(agg),'candidate fictional visitors',len(placed),'occupied candidate station groups',sum(q['candidateCount']>0 for q in stats))

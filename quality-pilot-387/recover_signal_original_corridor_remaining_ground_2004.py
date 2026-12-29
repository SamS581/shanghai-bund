"""Recover training-only static pavement and possible rail samples across the
remaining raised promenade. Use verified local 4m source-camera-height prior
only as a bounded filter, not as evidence of surveyed ground. All raw samples
remain private. Deterministic per-camera thinning controls memory."""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C=np.array([q['cameraLocalM']for q in P])@B.T;ss=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,:2],axis=0),axis=-1))];T=np.roll(C,-3,axis=0)-np.roll(C,3,axis=0);T[:3]=C[3]-C[0];T[-3:]=C[-1]-C[-4];T=T[:,:2];T/=np.linalg.norm(T,axis=1)[:,None].clip(1e-8);U=np.stack([-T[:,1],T[:,0]],1);kdt=cKDTree(C[:,:2]);s0=329.;end=510.1;rng=np.random.default_rng(1233);records=[];rails=[]
for j,q in enumerate(P):
 if q['role']!='train' or ss[j]<s0-25:continue
 id=q['id'];d=np.load(io.BytesIO(Z.read(f'depth/{id}.npz')));h,w=map(int,d['shape']);idx=d['index'];yu=idx//w;xu=idx%w;dep=d['depth'];sup=d['agree'];L=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-labels.png'))));lh,lw=L.shape;sem=L[np.minimum((yu+.5)/h*lh,lh-1).astype(int),np.minimum((xu+.5)/w*lw,lw-1).astype(int)]
 ok=(sup>=2)&(dep>2.5)&(dep<32.)&np.isin(sem,(0,1,3,4,5,9));theta=((xu[ok]+.5)/w-.5)*2*np.pi;e=(.5-(yu[ok]+.5)/h)*np.pi;ray=np.stack([-np.sin(theta)*np.cos(e),np.sin(e),np.cos(theta)*np.cos(e)],-1);W=(np.asarray(q['cameraLocalM'])+ray@np.asarray(q['rotationCameraToWorld']).T*dep[ok,None])@B.T;dist,i=kdt.query(W[:,:2]);off=np.sum((W[:,:2]-C[i,:2])*U[i],axis=1);z=W[:,2]-(C[i,2]-4.0);labels=sem[ok]
 scope=(ss[i]>=s0)&(ss[i]<=end)&(abs(ss[i]-ss[j])<32)
 g=scope&(abs(z)<.70)&(off>-10)&(off<15)&np.isin(labels,(0,1))
 rr=scope&(z>.25)&(z<1.6)&(off< -1.6)&(off>-12)&np.isin(labels,(3,4,5))
 for a,dest,maxn in [(np.flatnonzero(g),records,3200),(np.flatnonzero(rr),rails,1200)]:
  if len(a)>maxn:a=rng.choice(a,maxn,replace=False)
  if len(a):dest.append(np.c_[W[a],ss[i[a]],off[a],z[a],np.full(len(a),j),labels[a]])
 print(j,int(g.sum()),int(rr.sum()),flush=True)
A=np.concatenate(records)if records else np.empty((0,8));B0=np.concatenate(rails)if rails else np.empty((0,8));np.savez_compressed(R/'original-corridor-remaining-ground-rail-source-private.npz',ground=A,rail=B0)
out=dict(groundSamples=len(A),groundTrainingViews=len(set(A[:,6])),railSamples=len(B0),railTrainingViews=len(set(B0[:,6])),stationBounds=[s0,end],limits='Depth-correlated selected static samples around measured-height prior. No whole-photo reserve or exact rail line claim.')
(R/'original-corridor-remaining-ground-rail-metrics-private.json').write_text(json.dumps(out,indent=2));print(out,flush=True)

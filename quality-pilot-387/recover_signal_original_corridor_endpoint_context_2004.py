"""Recover training-only supported pavement points beyond the final target
endpoint, for visible scenery only (no expanded navigable route). Local
coordinate frame extends the measured seam, not a new mapped survey."""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
D=json.load(open(R/'original-corridor-sixth-refined-deck-private.json'));V=np.asarray(D['vertices']).reshape(-1,31,3);A=V[-1,15];T=V[-1,15]-V[-12,15];T[2]=0;T/=np.linalg.norm(T);U=V[-1,-1]-V[-1,0];U[2]=0;U-=T*(T@U);U/=np.linalg.norm(U);edge=(V[-1,[0,-1],:]-A)@U
out=[];rail=[];rng=np.random.default_rng(1244)
for j,q in enumerate(P):
 if q['role']!='train' or j<145:continue
 id=q['id'];d=np.load(io.BytesIO(Z.read(f'depth/{id}.npz')));h,w=map(int,d['shape']);idx=d['index'];yu=idx//w;xu=idx%w;dep=d['depth'];sup=d['agree'];L=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-labels.png'))));lh,lw=L.shape;sem=L[np.minimum((yu+.5)/h*lh,lh-1).astype(int),np.minimum((xu+.5)/w*lw,lw-1).astype(int)]
 ok=(sup>=2)&(dep>2.5)&(dep<55)&np.isin(sem,(0,1,3,4,5,8,9));theta=((xu[ok]+.5)/w-.5)*2*np.pi;e=(.5-(yu[ok]+.5)/h)*np.pi;ray=np.stack([-np.sin(theta)*np.cos(e),np.sin(e),np.cos(theta)*np.cos(e)],-1);W=(np.asarray(q['cameraLocalM'])+ray@np.asarray(q['rotationCameraToWorld']).T*dep[ok,None])@B.T
 s=(W-A)@T;u=(W-A)@U;z=W[:,2]-A[2];labels=sem[ok]
 scope=(s>-.5)&(s<52)&(u>edge[0]-4)&(u<edge[1]+12)
 g=scope&(abs(z)<1.2)&np.isin(labels,(0,1))
 rr=scope&(z>.15)&(z<2.)&(u<edge[0]+3.)&np.isin(labels,(3,4,5))
 for a,dest,maxn in [(np.flatnonzero(g),out,6000),(np.flatnonzero(rr),rail,3000)]:
  if len(a)>maxn:a=rng.choice(a,maxn,replace=False)
  if len(a):dest.append(np.c_[W[a],s[a],u[a],z[a],np.full(len(a),j),labels[a]])
 print(i if False else j,int(g.sum()),int(rr.sum()),flush=True)
G=np.concatenate(out)if out else np.empty((0,8));Rr=np.concatenate(rail)if rail else np.empty((0,8));np.savez_compressed(R/'original-corridor-endpoint-context-training-private.npz',ground=G,rail=Rr,origin=A,tangent=T,cross=U,edge=edge)
q=dict(groundSamples=len(G),railSamples=len(Rr),trainingGroundViews=len(set(G[:,6])),trainingRailViews=len(set(Rr[:,6])),groundExtentS=[float(G[:,3].min()),float(G[:,3].max())]if len(G)else [],sourceOnly=True,limits='Depth-correlated training ground points past final target; local tangent approximation, visible context only.')
(R/'original-corridor-endpoint-context-evidence-private.json').write_text(json.dumps(q,indent=2));print(q,flush=True)

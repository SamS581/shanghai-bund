"""Re-examine farther/lower source-supported road and sidewalk depth
measurements excluded by the raised-promenade depth filter. Training only."""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];rs=[];vs=[];cols=[]
for j,q in enumerate(P[:84]):
 if q['role']!='train':continue
 i=q['id'];d=np.load(io.BytesIO(Z.read(f'depth/{i}.npz')));h,w=map(int,d['shape']);idx=d['index'];D=d['depth'];Y=idx//w;X=idx%w;L=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{i}-labels.png'))));lh,lw=L.shape
 sem=L[np.minimum((Y+.5)/h*lh,lh-1).astype(int),np.minimum((X+.5)/w*lw,lw-1).astype(int)]
 theta=((X+.5)/w-.5)*2*np.pi;e=(.5-(Y+.5)/h)*np.pi;ray=np.stack([-np.sin(theta)*np.cos(e),np.sin(e),np.cos(theta)*np.cos(e)],-1);C=np.asarray(q['cameraLocalM']);world=C+(ray@np.asarray(q['rotationCameraToWorld']).T)*D[:,None];local=world-C
 ok=(d['agree']>=2)&(D>12)&(D<120)&np.isin(sem,(0,1))&(local[:,1]<-3.2)&(local[:,1]>-13)&(local[:,0]<-9)
 W=world[ok][:,[0,2,1]]*[1,-1,1]
 if len(W):
  rs.append(W);vs.extend([j]*len(W));cols.extend(sem[ok].tolist())
 print(j,int(ok.sum()),flush=True)
if not rs:raise SystemExit('No cross-supported lower street data')
W=np.concatenate(rs);view=np.array(vs);cls=np.array(cols);np.savez_compressed(R/'original-corridor-lower-street-supported-private.npz',world=W,view=view,label=cls)
print('TOTAL',len(W),'views',len(set(vs)),'height percentiles',np.percentile(W[:,2],[5,25,50,75,95]),flush=True)

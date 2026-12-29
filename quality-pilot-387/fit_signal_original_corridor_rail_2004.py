"""Estimate the riverside fence position from source-labelled supported depth.
Use only training photos, preserve independent reserves, record coverage and
uncertainty. No inferred rail is automatically installed."""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');D=json.loads(Z.read('poses.json'));P=D['poses'];F=json.load(open(R/'original-corridor-ground-section-fits-private.json'))['sections'];C=np.array([q['cameraLocalM']for q in P])[:,[0,2,1]]*[1,-1,1];points=[];views=[];semall=[]
for j,q in enumerate(P):
 if q['role']!='train':continue
 i=q['id'];d=np.load(io.BytesIO(Z.read(f'depth/{i}.npz')));h,w=map(int,d['shape']);idx=d['index'];yu=idx//w;xu=idx%w;depth=d['depth'];sup=d['agree'];label=np.array(Image.open(io.BytesIO(Z.read(f'train/{i}-labels.png'))));lh,lw=label.shape;sem=label[np.minimum((yu+.5)/h*lh,lh-1).astype(int),np.minimum((xu+.5)/w*lw,lw-1).astype(int)]
 theta=((xu+.5)/w-.5)*2*np.pi;e=(.5-(yu+.5)/h)*np.pi;ray=np.stack([-np.sin(theta)*np.cos(e),np.sin(e),np.cos(theta)*np.cos(e)],-1);world=np.asarray(q['cameraLocalM'])+(ray@np.asarray(q['rotationCameraToWorld']).T)*depth[:,None]
 ok=(sup>=2)&(depth<38)&(depth>2.5)&np.isin(sem,(4,5))&(world[:,1]>-2.0)&(world[:,1]<0.5)
 W=world[ok][:,[0,2,1]]*[1,-1,1]
 points.append(W);views.append(np.full(len(W),j,dtype=np.int16));semall.append(sem[ok])
V=np.concatenate(points);view=np.concatenate(views);sem=np.concatenate(semall);tree=cKDTree(V[:,:2]);records=[]
for d in F:
 c=np.array(d['center']);f=np.array(d['forward']);u=np.array(d['side']);p=np.array(d['plane']);K=np.array(tree.query_ball_point(c,15.),int);a=V[K];xy=a[:,:2]-c;x=xy@f;y=xy@u;z=a[:,2]-(p[0]*x+p[1]*y+p[2]);# river east/right => negative side
 ok=(abs(x)<6)&(y<-1)&(y>-14)&(z>.18)&(z<1.6);K=K[ok];x=x[ok];y=y[ok];z=z[ok]
 if len(K)<12:continue
 bins=np.arange(-14,-.99,.25);hist=np.zeros(len(bins)-1)
 for k,(lo,hi) in enumerate(zip(bins[:-1],bins[1:])):
  q=(y>=lo)&(y<hi);n=len(np.unique(view[K][q]));hist[k]=np.sqrt(q.sum())*n
 k=int(hist.argmax());side=(bins[k]+bins[k+1])/2;good=abs(y-side)<.35;n=len(np.unique(view[K][good]));count=good.sum();spread=float(np.median(abs(y[good]-np.median(y[good])))) if count else 99.
 if n<3 or count<12 or spread>.16:continue
 # Compare support relative to measured ground edge; far away labelled walls
 # are not automatically treated as railing. Use corroboration only.
 records.append(dict(row=d['poseRow'],station=d['station'],sideM=float(np.median(y[good])),heightMedianM=float(np.median(z[good])),sourceViews=n,points=int(count),lateralMADm=spread,groundLeft=d['left'],groundRight=d['right'],edgeDifferenceM=float(np.median(y[good])-d['left']),limits='Fence/wall-labelled source depth cluster; interpretation as rail needs image and geometric confirmation.'))
(R/'original-corridor-rail-clusters-private.json').write_text(json.dumps(records,indent=2));np.savez_compressed(R/'original-corridor-rail-source-points-private.npz',world=V,view=view,labels=sem)
print('fence/pole candidates',len(V),'local corroborated clusters',len(records),'first',[(a['row'],round(a['sideM'],2),a['sourceViews'],round(a['edgeDifferenceM'],2))for a in records[:10]],flush=True)

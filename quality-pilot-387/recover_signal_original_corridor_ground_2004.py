"""Recover measured ground samples from the user's saved prepared full
shoreline capture, preserving its original train/whole-photo holdout split.
Source range and semantic labels filter moving/non-ground surfaces. No
new camera estimates or previously missing source material are fabricated."""
import json,zipfile,io,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');D=json.loads(Z.read('poses.json'));P=D['poses'];out=[];colors=[];view=[];agree=[];summary=[]
for j,q in enumerate(P):
 if q['role']!='train':continue
 i=q['id'];d=np.load(io.BytesIO(Z.read(f'depth/{i}.npz')));h,w=map(int,d['shape']);idx=d['index'];depth=d['depth'];support=d['agree'];yu=idx//w;xu=idx%w;label=np.array(Image.open(io.BytesIO(Z.read(f'train/{i}-labels.png'))));rgb=np.array(Image.open(io.BytesIO(Z.read(f'train/{i}-rgb.webp'))));lh,lw=label.shape;rh,rw=rgb.shape[:2];ly=np.minimum((yu+.5)/h*lh,lh-1).astype(int);lx=np.minimum((xu+.5)/w*lw,lw-1).astype(int);sem=label[ly,lx]
 theta=((xu+.5)/w-.5)*2*np.pi;e=(.5-(yu+.5)/h)*np.pi;ray=np.stack([-np.sin(theta)*np.cos(e),np.sin(e),np.cos(theta)*np.cos(e)],-1);C=np.asarray(q['cameraLocalM']);world=C+(ray@np.asarray(q['rotationCameraToWorld']).T)*depth[:,None];local=world-C
 ok=(support>=2)&(depth<38)&(depth>2.5)&(e<-.055)&np.isin(sem,(0,1))&(local[:,1]<-.6)&(local[:,1]>-5.)
 if ok.sum()==0:continue
 W=world[ok][:,[0,2,1]]*[1,-1,1]
 ry=np.minimum((yu[ok]+.5)/h*rh,rh-1).astype(int);rx=np.minimum((xu[ok]+.5)/w*rw,rw-1).astype(int)
 col=rgb[ry,rx];lum=col.mean(-1);chrom=col.max(-1).astype(float)-col.min(-1);neutral=(lum>40)&(lum<225)&(chrom<75)
 W=W[neutral];col=col[neutral];s=support[ok][neutral]
 out.append(W.astype(np.float32));colors.append(col);view.append(np.full(len(W),j,dtype=np.int16));agree.append(s)
 summary.append(dict(poseRow=j,points=len(W),medianHeight=float(np.median(W[:,2])) if len(W) else None))
V=np.concatenate(out);RGB=np.concatenate(colors);ids=np.concatenate(view);agree=np.concatenate(agree)
np.savez_compressed(R/'original-corridor-measured-ground-private.npz',world=V,rgb=RGB,view=ids,sourceSupport=agree)
cameras=np.array([q['cameraLocalM']for q in P])[:,[0,2,1]]*[1,-1,1];roles=[q['role']for q in P]
(R/'original-corridor-pose-split-private.json').write_text(json.dumps(dict(source=D['source'],poses=P,limits='Original prepared capture train/whole-photo holdout split; physical scene alignment still needs independent validation.'),indent=2))
# Geographic-height diagnostic only, not a reconstruction render.
im=Image.new('RGB',(800,530),'#222');g=ImageDraw.Draw(im);lo=cameras[:,:2].min(0)-15;hi=cameras[:,:2].max(0)+15;scale=min(750/(hi[0]-lo[0]),470/(hi[1]-lo[1]));o=np.array([400,270]);mid=(lo+hi)/2
def pix(x):return (x-mid)*scale*[1,-1]+o
idx=np.arange(0,len(V),max(1,len(V)//60000));xy=pix(V[idx,:2]);ys=V[idx,2];norm=np.clip((ys+2)/4,0,1)
for p,t in zip(xy,norm):
 if 0<=p[0]<800 and 0<=p[1]<530:
  color=(int(t*220+15),int(120+60*(1-abs(t-.5)*2)),int((1-t)*220+15));g.point(tuple(p),fill=color)
for p,role in zip(pix(cameras[:,:2]),roles):g.ellipse((p[0]-2,p[1]-2,p[0]+2,p[1]+2),fill='red' if role=='holdout' else 'lime')
g.text((8,7),'Measured ground points; green training / red reserve camera centers',fill='white');im.save(R/'original-corridor-measured-ground-review-private.jpg',quality=93)
metrics=dict(source=D['source'],trainingViews=len(summary),holdouts=roles.count('holdout'),groundPoints=len(V),medianGroundHeightM=float(np.median(V[:,2])),heightP10P90=np.percentile(V[:,2],[10,90]).tolist(),cameraCount=len(P),pointRecords=summary)
(R/'original-corridor-ground-metrics-private.json').write_text(json.dumps(metrics,indent=2))
print({k:v for k,v in metrics.items()if k!='pointRecords'},flush=True)

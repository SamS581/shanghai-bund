"""Bake nearby native photographic texture onto the existing inferred pier
fronts only. Three-camera color agreement, static semantics, and at least two
near-depth confirmations; reject nonmatching surfaces and moving foreground.
Existing dimensions and locations are unchanged. No held-out colors are used.
"""
import io,json,zipfile,warnings
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
cv2.setNumThreads(1)
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');base=Path('restore/native-route')
verified=json.load(open(R/'original-corridor-native-source-verified-private.json'));assert verified['manifestsMatch'] and verified['roleDisjoint'] and verified['trainingCount']==144
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];native={}
for file in sorted(base.glob('*train*.zip')):
 z=zipfile.ZipFile(file);m=json.loads(z.read('manifest.json'));assert m['role']=='train'
 for q in m['images']:
  assert q['role']=='train';native[str(q['id'])]=z
assert set(native)=={str(q['id']) for q in poses if q['role']=='train'}
C=np.asarray([q['cameraLocalM']for q in poses]);Cb=C[:,[0,2,1]]*[1,-1,1]
G=json.load(open(R/'original-corridor-sixth-refined-deck-private.json'));P=json.load(open(R/'original-corridor-sixth-pier-selected-private.json'));rail=np.asarray(G['rail']);shore=np.asarray(G['shore']);ss=np.linspace(G['stationStart'],G['stationEnd'],len(rail));side=shore-rail;side[:,2]=0.;side/=np.linalg.norm(side,axis=1,keepdims=True).clip(1e-6);f=np.gradient(rail,axis=0);f[:,2]=0;f/=np.linalg.norm(f,axis=1,keepdims=True).clip(1e-6)
rec=[];sheet=Image.new('RGB',(960,210*len(P)),'#222');draw=ImageDraw.Draw(sheet)
for n,p in enumerate(P):
 a=np.asarray(p['base']['world']);st=p['base']['station'];i=int(np.argmin(abs(ss-st)));g=rail[i,2];h=min(1.50,a[2]-g)-.10;assert h>.5
 u=f[i];v=side[i];origin=np.array([a[0],a[1],g])-v*.225;nx=304;ny=max(100,int(np.ceil(h/.005)));xx,yy=np.meshgrid((np.arange(nx)+.5)/nx,(np.arange(ny)+.5)/ny);Wb=origin+(xx[...,None]-.5)*1.524*u+yy[...,None]*np.array([0,0,h]);W=Wb[..., [0,2,1]]*[1,1,-1]
 ids=sorted((j for j,q in enumerate(poses)if q['role']=='train' and np.dot(Cb[j]-origin,-v)>1.5 and np.linalg.norm(Cb[j]-origin)<25),key=lambda j:float(np.linalg.norm(Cb[j]-origin)))[:12]
 cols=[];gates=[];strict=[];dists=[]
 for j in ids:
  q=poses[j];id=str(q['id']);bgr=cv2.imdecode(np.frombuffer(native[id].read(id+'.jpg'),dtype=np.uint8),cv2.IMREAD_COLOR);assert bgr.shape[:2]==(3840,7680)
  lab=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-labels.png'))));dd=np.load(io.BytesIO(Z.read(f'depth/{id}.npz')));dh,dw=map(int,dd['shape']);dep=np.full(dh*dw,np.nan,np.float32);ii=dd['agree']>=2;dep[dd['index'][ii]]=dd['depth'][ii];dep=dep.reshape(dh,dw)
  ray=W-np.asarray(q['cameraLocalM']);dist=np.linalg.norm(ray,axis=-1);ray/=dist[...,None].clip(1e-6);local=ray@np.asarray(q['rotationCameraToWorld']);s=np.arctan2(-local[...,0],local[...,2])/(2*np.pi)+.5;t=.5-np.arcsin(np.clip(local[...,1],-1,1))/np.pi
  col=cv2.remap(bgr,(s*7680-.5).astype(np.float32),np.clip(t*3840-.5,0,3839).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1].copy();del bgr
  lh,lw=lab.shape;sem=lab[np.clip((t*lh).astype(int),0,lh-1),np.minimum((s%1*lw).astype(int),lw-1)];d0=dep[np.clip((t*dh).astype(int),0,dh-1),np.minimum((s%1*dw).astype(int),dw-1)];lum=col.mean(-1);chrom=col.max(-1)-col.min(-1);norm=(np.asarray(q['cameraLocalM'])[None,None,:]-W)@np.array([-v[0],0,v[1]])/dist
  close=np.isfinite(d0)&(abs(d0-dist)<.65);valid=(dist>2.0)&(dist<25)&(norm>.30)&np.isin(sem,(2,3,4))&~(np.isfinite(d0)&(abs(d0-dist)>1.1))&(lum>.15*255)&(lum<.83*255)&(chrom<.22*255)
  if n==0:print('DIAG',j,'labels',dict(zip(*[q.tolist()for q in np.unique(sem,return_counts=True)])),'depth finite',int(np.isfinite(d0).sum()),'near',int(close.sum()),'normal',float(np.median(norm)),'valid',int(valid.sum()),'strict',int((valid&close).sum()),flush=True)
  cols.append(col);gates.append(valid);strict.append(valid&close);dists.append(dist)
 if len(cols)<3:continue
 T=np.stack(cols);Q=np.stack(gates);S=np.stack(strict);DD=np.stack(dists);A=T.astype(np.float32)/255
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(np.where(Q[...,None],A,np.nan),axis=0)
 diff=np.mean(abs(A-med),-1);ok=Q&(diff<.075); good=(ok.sum(0)>=3)&((ok&S).sum(0)>=2);nearest=np.argmin(np.where(ok,DD+35*diff,np.inf),axis=0);best=np.take_along_axis(T,nearest[None,...,None],axis=0)[0];frac=float(good.mean());print(p['name'],len(ids),int(good.sum()),frac,flush=True)
 if good.sum()<30:continue
 fill=np.median(best[good],axis=0);best[~good]=fill;soft=gaussian_filter(good.astype(np.float32),.7)*good
 atlas=f'original-corridor-sixth-pier-{p["name"]}-atlas-private.jpg';mask=f'original-corridor-sixth-pier-{p["name"]}-mask-private.png';Image.fromarray(best[::-1]).save(R/atlas,quality=96,subsampling=0);Image.fromarray(np.uint8(soft[::-1]*255)).save(R/mask)
 item=dict(name=p['name'],origin=origin.tolist(),along=u.tolist(),normal=(-v).tolist(),widthM=1.524,heightM=float(h),atlas=atlas,mask=mask,supportedTexels=int(good.sum()),supportedFraction=frac,trainingViews=len(ids),medianSRGB=(fill/255).tolist(),selected=frac>.08);rec.append(item)
 im=Image.fromarray(best[::-1]);im.thumbnail((450,180));sheet.paste(im,(0,n*210+20));m=Image.fromarray(np.uint8(good[::-1]*255));m.thumbnail((450,180));sheet.paste(m,(480,n*210+20));draw.text((3,n*210+2),f"pier {p['name']} | source consensus {frac:.1%}",fill='white')
(R/'original-corridor-sixth-pier-atlas-prep-private.json').write_text(json.dumps(rec,indent=2));sheet.save(R/'original-corridor-sixth-pier-atlas-review-private.jpg',quality=92);print('qualified',sum(x['selected']for x in rec),'of',len(P),'total supported',sum(x['supportedTexels']for x in rec),flush=True)

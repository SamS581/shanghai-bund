"""Estimate relative source pavement brightness near calibrated lanterns.
Training-only unoccluded static ground samples; paired per-photo ratios,
not absolute radiometry, not exact lamp wattage or night measurements."""
import numpy as np,json,zipfile,io
from pathlib import Path
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];C=np.array([q['cameraLocalM']for q in P]);B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);st=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,[0,2]],axis=0),axis=-1))];V=np.concatenate([np.asarray(json.load(open(R/f'original-corridor-{reg}-refined-deck-private.json'))['vertices']).reshape(-1,31,3)for reg in ('fifth','sixth')]);V=V[:,3:29:2].reshape(-1,3)
lamps=json.load(open(R/'original-corridor-remaining-pier-selected-private.json'));vendors=np.asarray([q['base'][:2]for q in json.load(open(R/'original-corridor-remaining-vendor-fits-private.json'))]);pairs=[]
for i,p in enumerate(lamps):
 center=np.asarray(p['base']['world']);dist=np.linalg.norm(V[:,:2]-center[:2],axis=1);near=(dist>1.3)&(dist<3.6);far=(dist>5.0)&(dist<8.5);other=np.min(np.linalg.norm(V[:,None,:2]-np.array([q['base']['world'][:2]for j,q in enumerate(lamps)if j!=i])[None,:,:],axis=-1),axis=1);vendor=np.min(np.linalg.norm(V[:,None,:2]-vendors[None,:,:],axis=-1),axis=1);far&=other>3.5;near&=vendor>2.7;far&=vendor>2.7
 Wb=V[near|far];n=near[near|far];W=Wb@B;rat=[];nobs=[]
 for j,q in enumerate(P):
  if q['role']!='train' or abs(st[j]-p['base']['station'])>20:continue
  id=str(q['id']);im=np.array(Image.open(io.BytesIO(Z.read(f'train/{id}-rgb.webp'))).convert('RGB'));L=np.array(Image.open(io.BytesIO(Z.read(f'train/{id}-labels.png'))));dl=np.load(io.BytesIO(Z.read(f'depth/{id}.npz')));dh,dw=map(int,dl['shape']);dep=np.full(dh*dw,np.nan,np.float32);ii=dl['agree']>=2;dep[dl['index'][ii]]=dl['depth'][ii];dep=dep.reshape(dh,dw)
  ray=W-np.asarray(q['cameraLocalM']);d=np.linalg.norm(ray,axis=-1);ray/=d[:,None].clip(1e-6);r=ray@np.asarray(q['rotationCameraToWorld']);u=np.arctan2(-r[:,0],r[:,2])/(2*np.pi)+.5;v=.5-np.arcsin(np.clip(r[:,1],-1,1))/np.pi;lh,lw=L.shape;sem=L[np.clip((v*lh).astype(int),0,lh-1),np.minimum((u%1*lw).astype(int),lw-1)];d0=dep[np.clip((v*dh).astype(int),0,dh-1),np.minimum((u%1*dw).astype(int),dw-1)];rgb=im[np.clip((v*im.shape[0]).astype(int),0,im.shape[0]-1),np.minimum((u%1*im.shape[1]).astype(int),im.shape[1]-1)].astype(float)/255;lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);lum=lin@np.array([.2126,.7152,.0722]);ok=(d>2.5)&(d<28)&(ray[:,1]<-.1)&np.isin(sem,(0,1))&~(np.isfinite(d0)&(d0<d-.65))&(rgb.mean(1)>.14)&(rgb.mean(1)<.9)&(np.ptp(rgb,axis=1)<.22)
  a=lum[ok&n];b=lum[ok&~n]
  if len(a)<8 or len(b)<8:continue
  rat.append(float(np.median(a)/max(.001,np.median(b))));nobs.append([len(a),len(b)])
 if len(rat)>=2:
  pairs.append(dict(index=i,name=p['name'],trainingViews=len(rat),medianRelativeLinearLum=float(np.median(rat)),nearSamples=int(sum(a for a,b in nobs)),farSamples=int(sum(b for a,b in nobs))))
D=dict(lamps=pairs,qualifiedLamps=len(pairs),medianMeasuredRatio=float(np.median([q['medianRelativeLinearLum']for q in pairs]))if pairs else None,limits='Relative source dusk-image pavement luminance only, approximate sRGB inverse and per-photo ratios, source lamp positions anchored but intensity and night lighting inferred.')
(R/'original-corridor-lamp-pool-evidence-private.json').write_text(json.dumps(D,indent=2));print(D,flush=True)

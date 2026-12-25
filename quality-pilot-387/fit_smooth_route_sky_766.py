"""Train geography/time-stratified sky radiance anchors across the original
continuous capture. No scene foreground or holdout data enters any anchor.
Smooth along-route linear-radiance interpolation approximates photographed
dusk progression while avoiding abrupt sky changes. Day/night unchanged."""
import json,numpy as np,cv2,warnings
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter
cv2.setNumThreads(1);p=Path('quality-pilot-387');o=p/'route-sky-766';o.mkdir(exist_ok=True);P=json.load(open('capture/poses.json'))['poses'];train=[q for q in P if q['role']=='train'];H,W=192,384;Y,X=np.mgrid[:H,:W].astype('f4');az=(X+.5)/W*2*np.pi;el=(.5-(Y+.5)/H)*np.pi;ray=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1)
def project(q,role):
 Q=ray@np.asarray(q['rotationCameraToWorld']);U=np.arctan2(Q[...,0],-Q[...,2])%(2*np.pi)/(2*np.pi);V=.5-np.arcsin(np.clip(Q[...,1],-1,1))/np.pi
 def rem(im,mode):return cv2.remap(im,(U*im.shape[1]-.5).astype('f4'),(V*im.shape[0]-.5).astype('f4'),mode,borderMode=cv2.BORDER_WRAP)
 I=np.array(Image.open(Path('capture')/role/(q['id']+'-rgb.webp')).convert('RGB'));L=np.array(Image.open(Path('capture')/role/(q['id']+'-labels.png')));mask=cv2.erode((rem(L,cv2.INTER_NEAREST)==10).astype('u1'),np.ones((3,3),'u1'))>0;mask&=el>.025;return rem(I,cv2.INTER_LINEAR),mask
A=[];M=[];zv=[]
for q in train:a,m=project(q,'train');A.append(a);M.append(m);zv.append(q['cameraLocalM'][2])
A=np.array(A);M=np.array(M);zv=np.array(zv)
def image(path):return np.array(Image.open(path).convert('RGB').resize((W,H),Image.Resampling.BILINEAR),dtype='f4')
base=image(p/'route-sky-764/route-dusk-sky-764.png');old=image(p/'dusk-sky-consensus.png')
# Uniform ~75m stations from training extent, predeclared independently of
# holdouts. Local training ±65m, robust median, preserve global if unsupported.
anchor=np.linspace(zv.min(),zv.max(),8);maps=[];manifest=[]
for i,z in enumerate(anchor):
 take=abs(zv-z)<66.;B=A[take];mask=M[take];cnt=mask.sum(0);valid=np.where(mask[...,None],B,np.nan)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore');med=np.nanmedian(valid,axis=0);dev=np.nanmedian(abs(valid-med[None]),axis=(0,3))
 good=(cnt>=4)&(dev<27)&(el>.025)&np.isfinite(med).all(-1);w=good.astype('f4')*np.minimum(cnt,16)
 diff=np.where(good[...,None],med-base,0);num=gaussian_filter(diff*w[...,None],sigma=(1.0,2.2,0),mode=('nearest','wrap','nearest'));den=gaussian_filter(w,sigma=(1.,2.2),mode=('nearest','wrap'));cor=num/np.maximum(den[...,None],1e-6);gate=np.clip(den/1.5,0,1);local=np.uint8(np.clip(base+cor*gate[...,None],0,255));maps.append(local)
 f=f'anchor-{i:02d}.png';Image.fromarray(local).resize((768,384),Image.Resampling.BICUBIC).save(o/f);manifest.append({'stationM':float(z),'file':f,'trainingCameras':int(take.sum()),'supportedDirections':int(good.sum())})
def lin(v):
 x=v/255.;return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def srgb(v):return np.clip(np.where(v<=.0031308,12.92*v,1.055*np.power(np.maximum(v,0),1/2.4)-.055)*255,0,255)
def mix(z):
 j=int(np.clip(np.searchsorted(anchor,z)-1,0,len(anchor)-2));t=float(np.clip((z-anchor[j])/(anchor[j+1]-anchor[j]),0,1));t=t*t*(3-2*t);return srgb(lin(maps[j])*(1-t)+lin(maps[j+1])*t),j,t
rows=[]
for q in P:
 if q['role']!='holdout':continue
 I,m=project(q,'holdout');m&=el>.07
 if m.sum()<500:continue
 X,j,t=mix(q['cameraLocalM'][2]);E=lambda v:float(abs(v.astype('f4')-I)[m].mean()/255);rows.append({'stationM':q['cameraLocalM'][2],'skyPixels':int(m.sum()),'base':E(old),'global764':E(base),'smooth766':E(X),'anchorPair':j,'weight':t})
r={'trainingCameras':len(train),'wholePhotoHoldouts':len(rows),'anchors':manifest,'meanBase':float(np.mean([r['base'] for r in rows])),'meanGlobal764':float(np.mean([r['global764'] for r in rows])),'meanSmooth766':float(np.mean([r['smooth766'] for r in rows])),'improvedVsBase':sum(r['smooth766']<r['base'] for r in rows),'improvedVsGlobal':sum(r['smooth766']<r['global764'] for r in rows),'results':rows,'limits':'Training-only directional appearance anchors representing captured dusk progression. Position-conditioned smooth transition is an approximation of time/exposure variation, not an exact physical atmosphere at one instant. Actual renderer validation pending.'};(o/'sky-766-public.json').write_text(json.dumps(r,indent=2));(o/'manifest-private.json').write_text(json.dumps({'anchors':manifest,'mix':'linear radiance smoothstep'},indent=2));print({k:v for k,v in r.items() if k not in ['results','anchors']},flush=True)

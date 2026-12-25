"""Complete-route coherent dusk sky candidate. Use all frozen training
camera positions (not a local region), fit robust direction-only color
with semantic unobstructed sky and smoothly constrained extrapolation.
Compare all held-out sky directions; no heldout optimization."""
import cv2,numpy as np,json,warnings
from PIL import Image
from pathlib import Path
from scipy.ndimage import gaussian_filter
cv2.setNumThreads(1);p=Path('quality-pilot-387');o=p/'route-sky-764';o.mkdir(exist_ok=True);poses=json.load(open('capture/poses.json'))['poses'];train=[q for q in poses if q['role']=='train'];H,W=192,384;Y,X=np.mgrid[:H,:W].astype('f4');az=(X+.5)/W*2*np.pi;el=(.5-(Y+.5)/H)*np.pi;ray=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1)
def project(q,role):
 Q=ray@np.asarray(q['rotationCameraToWorld']);U=np.arctan2(Q[...,0],-Q[...,2])%(2*np.pi)/(2*np.pi);V=.5-np.arcsin(np.clip(Q[...,1],-1,1))/np.pi
 def rem(im,mode):return cv2.remap(im,(U*im.shape[1]-.5).astype('f4'),(V*im.shape[0]-.5).astype('f4'),mode,borderMode=cv2.BORDER_WRAP)
 I=np.array(Image.open(Path('capture')/role/(q['id']+'-rgb.webp')).convert('RGB'));L=np.array(Image.open(Path('capture')/role/(q['id']+'-labels.png')));mask=cv2.erode((rem(L,cv2.INTER_NEAREST)==10).astype('u1'),np.ones((3,3),'u1'))>0;mask&=el>.035;return rem(I,cv2.INTER_LINEAR),mask
A=[];M=[]
for q in train:
 a,m=project(q,'train');A.append(a);M.append(m)
A=np.array(A);M=np.array(M);cnt=M.sum(0);V=np.where(M[...,None],A,np.nan)
with warnings.catch_warnings():warnings.simplefilter('ignore');med=np.nanmedian(V,axis=0);dev=np.nanmedian(np.abs(V-med[None]),axis=(0,3))
def image(path):return np.array(Image.open(path).convert('RGB').resize((W,H),Image.Resampling.BILINEAR),dtype='f4')
base=image(p/'dusk-sky-consensus.png');oldGlobal=image(p/'dusk-sky-global-485.png');central=image(p/'central-sky-752/central-sky-local-752.png')
good=(cnt>=10)&(dev<30)&(el>.035)&np.isfinite(med).all(-1);w=good.astype('f4')*np.minimum(cnt,40);diff=np.where(good[...,None],med-oldGlobal,0.);num=gaussian_filter(diff*w[...,None],sigma=(1.1,2.5,0),mode=('nearest','wrap','nearest'));den=gaussian_filter(w,sigma=(1.1,2.5),mode=('nearest','wrap'));corr=num/np.maximum(den[...,None],1e-6);gate=np.clip(den/4.,0,1);global764=np.uint8(np.clip(oldGlobal+corr*gate[...,None],0,255));Image.fromarray(global764).resize((768,384),Image.Resampling.BICUBIC).save(o/'route-dusk-sky-764.png')
rows=[]
for q in poses:
 if q['role']!='holdout':continue
 I,m=project(q,'holdout');m&=el>.07
 if m.sum()<500:continue
 E=lambda X:float(abs(X.astype('f4')-I)[m].mean()/255)
 rows.append({'stationM':q['cameraLocalM'][2],'skyPixels':int(m.sum()),'existing':E(base),'global485':E(oldGlobal),'central752':E(central),'full764':E(global764)})
keys=['existing','global485','central752','full764'];r={'trainingCameras':len(train),'supportedDirections':int(good.sum()),'wholePhotoHoldouts':len(rows),'means':{k:float(np.mean([x[k] for x in rows])) for k in keys},'improvedVersusExisting':{k:sum(x[k]<x['existing'] for x in rows) for k in keys[1:]},'results':rows,'limits':'Source-level sky directional comparison only. A single physically coherent sky over entire route; observed temporal/exposure variation cannot be reproduced exactly. Actual day/night render unchanged. Need representative actual full-route dusk tests.'};(o/'route-sky-764-public.json').write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='results'},flush=True)

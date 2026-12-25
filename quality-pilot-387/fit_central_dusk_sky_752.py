"""Local dusk sky source consensus for the central promenade, preserving
real temporal/geographic color variation along the photograph walk.
Training-only semantic sky; unsupported directions remain global fallback.
A single smooth sky at any one position, no panorama foreground."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter,gaussian_filter1d
import warnings
cv2.setNumThreads(1);p=Path('quality-pilot-387');out=p/'central-sky-752';out.mkdir(exist_ok=True);poses=json.load(open('capture/poses.json'))['poses'];train=[q for q in poses if q['role']=='train' and -45<q['cameraLocalM'][2]<125]
H,W=384,768;Y,X=np.mgrid[:H,:W].astype('f4');az=(X+.5)/W*2*np.pi;el=(.5-(Y+.5)/H)*np.pi;ray=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1)
def project(q,role):
 Q=ray@np.asarray(q['rotationCameraToWorld']);U=np.arctan2(Q[...,0],-Q[...,2])%(2*np.pi)/(2*np.pi);V=.5-np.arcsin(np.clip(Q[...,1],-1,1))/np.pi
 def rem(im,mode):return cv2.remap(im,(U*im.shape[1]-.5).astype('f4'),(V*im.shape[0]-.5).astype('f4'),mode,borderMode=cv2.BORDER_WRAP)
 I=np.array(Image.open(Path('capture')/role/(q['id']+'-rgb.webp')).convert('RGB'));L=np.array(Image.open(Path('capture')/role/(q['id']+'-labels.png')));mask=cv2.erode((rem(L,cv2.INTER_NEAREST)==10).astype('u1'),np.ones((3,3),'u1'))>0;mask&=el>.035;return rem(I,cv2.INTER_LINEAR),mask
A=[];M=[]
for q in train:
 a,m=project(q,'train');A.append(a);M.append(m)
A=np.array(A);M=np.array(M);cnt=M.sum(0);val=np.where(M[...,None],A,np.nan)
with warnings.catch_warnings():warnings.simplefilter('ignore');med=np.nanmedian(val,axis=0);dev=np.nanmedian(np.abs(val-med[None]),axis=(0,3))
base=np.array(Image.open(p/'dusk-sky-consensus.png').convert('RGB').resize((W,H)),dtype='f4');global0=np.array(Image.open(p/'dusk-sky-global-485.png').convert('RGB').resize((W,H)),dtype='f4')
# Fit source difference against existing sky per elevation with cyclic
# smoothing. Local calibration must not alter unsupported low sky.
good=(cnt>=6)&(dev<22)&(el>.035)&np.isfinite(med).all(-1);diff=np.where(good[...,None],med-base,0.);w=good.astype('f4')*np.minimum(cnt,20);num=gaussian_filter(diff*w[...,None],sigma=(2.2,5.,0),mode=('nearest','wrap','nearest'));den=gaussian_filter(w,sigma=(2.2,5.),mode=('nearest','wrap'));corr=num/np.maximum(den[...,None],1e-6);gate=np.clip(den/2.8,0,1);candidate=np.clip(base+corr*gate[...,None],0,255);candidate=np.uint8(candidate)
Image.fromarray(candidate).save(out/'central-sky-local-752.png');np.savez_compressed(out/'support-private.npz',count=cnt,gate=gate,median=np.nan_to_num(med).astype('u1'))
# holdout is a whole photo, not used in fitting. Static directional sky.
rows=[]
for q in poses:
 if q['role']!='holdout' or not -45<q['cameraLocalM'][2]<125:continue
 R,m=project(q,'holdout');m&=el>.07;E=lambda x:float(np.abs(x.astype('f4')-R)[m].mean()/255);rows.append({'stationM':q['cameraLocalM'][2],'pixels':int(m.sum()),'existing':E(base),'global485':E(global0),'local752':E(candidate)})
r={'regionalTrainingViews':len(train),'supportPixels':int(good.sum()),'wholePhotoHoldouts':len(rows),'results':rows,'meanExisting':float(np.mean([q['existing'] for q in rows])),'meanGlobal485':float(np.mean([q['global485'] for q in rows])),'meanLocal':float(np.mean([q['local752'] for q in rows])),'limits':'World directional local source-level comparison, not actual render. Existing sky retained where local evidence is missing. The captured sky changes over time; geographic interpolation is an approximate replay of dusk appearance.'};(out/'sky-752-public.json').write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='results'})

"""Compare two fixed direction sky textures against actual reserved panoramas.
No geometry or renderer claim; exact world spherical calibration and fixed
semantic sky mask, source RGB MAE only."""
import json,numpy as np,cv2
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387');P=json.load(open('capture/poses.json'))['poses'];poses=[q for q in P if q['role']=='holdout'];H,W=192,384;y,x=np.mgrid[:H,:W].astype('f4');az=(x+.5)/W*2*np.pi;el=(.5-(y+.5)/H)*np.pi;ray=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1)
base=np.asarray(Image.open(p/'dusk-sky-consensus.png').convert('RGB').resize((W,H),Image.Resampling.BILINEAR),dtype='f4')/255;cand=np.asarray(Image.open(p/'dusk-sky-global-485.png').convert('RGB').resize((W,H),Image.Resampling.BILINEAR),dtype='f4')/255;rows=[]
for q in poses:
 local=ray@np.asarray(q['rotationCameraToWorld']);n=np.linalg.norm(local,axis=-1);U=np.arctan2(local[...,0],-local[...,2])%(2*np.pi)/(2*np.pi);V=.5-np.arcsin(local[...,1]/n)/np.pi
 I=np.asarray(Image.open(Path('capture/holdout',q['id']+'-rgb.webp')).convert('RGB'));L=np.asarray(Image.open(Path('capture/holdout',q['id']+'-labels.png')))
 def rem(a,mode):return cv2.remap(a,(U*a.shape[1]-.5).astype('f4'),(V*a.shape[0]-.5).astype('f4'),mode,borderMode=cv2.BORDER_WRAP)
 ref=rem(I,cv2.INTER_LINEAR).astype('f4')/255;lab=rem(L,cv2.INTER_NEAREST);mask=(el>.07)&(cv2.erode((lab==10).astype('u1'),np.ones((3,3),'u1'))>0)
 if mask.sum()<500:continue
 e0=float(np.abs(base-ref)[mask].mean());e1=float(np.abs(cand-ref)[mask].mean());rows.append({'stationM':round(q['cameraLocalM'][2],2),'fixedSkyPixels':int(mask.sum()),'oldRGBMAE':e0,'globalRGBMAE':e1})
rep={'wholePhotoHoldouts':len(rows),'meanOldRGBMAE':float(np.mean([q['oldRGBMAE'] for q in rows])),'meanGlobalRGBMAE':float(np.mean([q['globalRGBMAE'] for q in rows])),'improvedViews':sum(q['globalRGBMAE']<q['oldRGBMAE'] for q in rows),'results':rows,'limits':'Source-level heldout directional sky texture test, not actual render; single sky shared over route.'};(p/'dusk-sky-global-485-evaluation.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='results'})

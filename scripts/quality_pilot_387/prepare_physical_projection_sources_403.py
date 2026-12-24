"""Source-native fixed physical city projection datasets. Five actual public
Mapillary frozen training panoramas, two licensed daylight anchors, one licensed
night anchor. Building-only source masks exclude people, water, sky, foliage
and nearby fixtures. No held-out image used."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
cv2.setNumThreads(2)
root=Path('quality-pilot-387');out=root/'physical-sources-403';out.mkdir(exist_ok=True)
m=json.load(open('release382/Full-scene/scene-manifest.json'));poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};meta=m['eastPhotoSurfaces'];available=[q for q in meta['sources'] if poses.get(q['id'],{}).get('role')=='train' and Path('full-originals',q['id']+'.jpg').is_file()]
sources=[]
for z0 in [-185,-60,60,190,275]:
 s=min(available,key=lambda q:abs(q['cameraWorldM'][2]-z0));available.remove(s);q=poses[s['id']];assert q['role']=='train'
 N=1920;Y,X=np.mgrid[:N,:N].astype('f4');K=np.asarray(s['intrinsicsNormalized']);R=np.asarray(s['rotationWorldToCamera']);C=np.asarray(s['cameraWorldM']);ray=np.stack([((X+.5)/N-K[2])/K[0],((Y+.5)/N-K[3])/K[1],np.ones_like(X)],-1)@R
 local=ray@np.asarray(q['rotationCameraToWorld']);nn=np.linalg.norm(local,axis=-1);u=(np.arctan2(local[...,0],-local[...,2])%(2*np.pi))/(2*np.pi);v=.5-np.arcsin(np.clip(local[...,1]/nn,-1,1))/np.pi
 def sample(im,mode):return cv2.remap(im,(u*im.shape[1]-.5).astype('f4'),(v*im.shape[0]-.5).astype('f4'),mode,borderMode=cv2.BORDER_WRAP)
 I=np.asarray(Image.open(Path('full-originals',s['id']+'.jpg')).convert('RGB'));L=np.asarray(Image.open(Path('capture/train',s['id']+'-labels.png')));rgb=sample(I,cv2.INTER_CUBIC);lbl=sample(L,cv2.INTER_NEAREST)
 slope=ray[...,1]/np.linalg.norm(ray[...,[0,2]],axis=-1)
 # Source labels are privacy-blurred public Mapillary training masks. Keep
 # only photographed distant buildings; no water/person/light fixture texture.
 mask=np.isin(lbl,[2,3])&(slope>-.035);mask=cv2.morphologyEx(mask.astype('u1'),cv2.MORPH_CLOSE,np.ones((3,3),'u1'))>0
 # Very small mask holes are allowable segmentation uncertainty, retain actual
 # source colors; aperture and broad sky holes remain open.
 n,L,stats,_=cv2.connectedComponentsWithStats(mask.astype('u1'),8);keep=stats[:,cv2.CC_STAT_AREA]>24;keep[0]=False;mask=keep[L]
 a=cv2.GaussianBlur(np.uint8(mask)*255,(3,3),.55)
 fn=f'dusk-{s["id"]}.png';Image.fromarray(np.dstack([rgb,a])).save(out/fn,compress_level=3)
 rec={'key':f'dusk-{len(sources)}','mode':'dusk','photoId':s['id'],'sourceFile':str(out/fn),'cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'intrinsicsNormalized':K.tolist(),'imageSize':[N,N],'source':'andreymaznyak / Mapillary CC BY-SA4.0','actualBuildingPixels':int((a>127).sum()),'limits':'Original frozen training panorama, building-only source semantic mask. Near objects excluded by label and elevation.'};sources.append(rec);print(rec['key'],s['id'],C.tolist(),rec['actualBuildingPixels'],flush=True)
# Day photographs are calibrated actual source anchors nearest N/S and
# masked from actual source; no depth-surface shape reused here.
for idx,file in [(0,'native-day-north-397/day-north-color.png'),(2,'native-day-gps/day-2-color.png')]:
 s=next(v for v in json.load(open(root/'assets/day/gps-calibration-392.json'))['sources'] if v['sourceIndex']==idx);W,H=s['calibrationSize'];f=s['focalPxAt1200'];cx,cy=s['principalAt1200'];I=Image.open(root/file)
 rec={'key':f'day-{idx}','mode':'day','sourceFile':str(root/file),'cameraWorldM':s['cameraWorldM'],'rotationWorldToCamera':s['rotationWorldToCamera'],'intrinsicsNormalized':[f/W,f/H,cx/W,cy/H],'imageSize':list(I.size),'source':s['source'],'license':'CC0 (DvTor8303)' if idx==0 else 'CC BY4.0 (Quintin Soloviev)','limits':'GPS constrained approximate cropped-camera fit, source native actual RGB and silhouette alpha.'};sources.append(rec)
s=json.load(open(root/'assets/night/physical-calibration-396.json'))['sources'][0];W,H=s['calibrationSize'];f=s['focalPxAt1200'];cx,cy=s['principalAt1200'];file=root/'native-night-396/night-color.png';I=Image.open(file)
sources.append({'key':'night-0','mode':'night','sourceFile':str(file),'cameraWorldM':s['cameraWorldM'],'rotationWorldToCamera':s['rotationWorldToCamera'],'intrinsicsNormalized':[f/W,f/H,cx/W,cy/H],'imageSize':list(I.size),'source':s['source'],'license':'Ernest Jourdier CC BY4.0','limits':'Approximate physical shore camera, actual night lights and silhouette. No exact survey.'})
(out/'manifest.json').write_text(json.dumps({'sources':sources,'limits':'All training/public licensed source data. Dusk underlying photos Mapillary CC BY-SA4.0, do not remove attribution; derived textures retained privately until distribution.'},indent=2))

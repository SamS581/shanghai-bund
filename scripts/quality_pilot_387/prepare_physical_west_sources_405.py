"""Photograph-aligned context texture inputs for physical historic-bank
buildings. Seven original public Mapillary TRAIN panoramas; actual building
semantic mask excludes trees, people, roads and vehicles. Existing native
landmark atlas remains preferred for documented front facades."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
cv2.setNumThreads(2)
root=Path('quality-pilot-387');out=root/'physical-west-sources-405';out.mkdir(exist_ok=True);poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];available=poses.copy();N=1920;Y,X=np.mgrid[:N,:N].astype('f4');f=.5/np.tan(np.deg2rad(48));fw=np.array([-1.,-.035,0]);fw/=np.linalg.norm(fw);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);up=np.cross(right,fw);R=np.stack([right,-up,fw]);K=[float(f),float(f),.5,.5];rays=np.stack([((X+.5)/N-.5)/f,((Y+.5)/N-.5)/f,np.ones_like(X)],-1)@R
rows=[]
for z0 in [-180,-110,-40,30,100,175,260]:
 q=min(available,key=lambda s:abs(s['cameraLocalM'][2]-z0));available.remove(q);local=rays@np.asarray(q['rotationCameraToWorld']);norm=np.linalg.norm(local,axis=-1);u=(np.arctan2(local[...,0],-local[...,2])%(2*np.pi))/(2*np.pi);v=.5-np.arcsin(np.clip(local[...,1]/norm,-1,1))/np.pi
 def sample(a,mode):return cv2.remap(a,(u*a.shape[1]-.5).astype('f4'),(v*a.shape[0]-.5).astype('f4'),mode,borderMode=cv2.BORDER_WRAP)
 I=np.asarray(Image.open(Path('full-originals',q['id']+'.jpg')).convert('RGB'));L=np.asarray(Image.open(Path('capture/train',q['id']+'-labels.png')));rgb=sample(I,cv2.INTER_CUBIC);lab=sample(L,cv2.INTER_NEAREST);mask=np.isin(lab,[2,3]);mask=cv2.erode(mask.astype('u1'),np.ones((3,3),'u1'))>0
 # Avoid disconnected tiny semantic false positives, and sky at upper
 # extreme where no actual facade extends.
 n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype('u1'),8);keep=stats[:,cv2.CC_STAT_AREA]>=64;keep[0]=False;mask=keep[labels]
 a=cv2.GaussianBlur(mask.astype('u1')*255,(3,3),.55);key=f'west-{len(rows)}';fn=out/(key+'.png');Image.fromarray(np.dstack([rgb,a])).save(fn,compress_level=3)
 rec={'key':key,'mode':'dusk','photoId':q['id'],'cameraWorldM':q['cameraLocalM'],'rotationWorldToCamera':R.tolist(),'intrinsicsNormalized':K,'imageSize':[N,N],'sourceFile':str(fn),'source':'andreymaznyak / Mapillary CC BY-SA4.0 frozen training capture','actualBuildingPixels':int((a>127).sum()),'limits':'Native source rectification; semantic building mask excludes dynamic and plant objects. Projection uses independently generated physical visibility cache.'};rows.append(rec);print(key,q['id'],q['cameraLocalM'],rec['actualBuildingPixels'],flush=True)
(out/'manifest.json').write_text(json.dumps({'sources':rows,'limits':'Public training photographs only. No held-out references or private source data.'},indent=2))

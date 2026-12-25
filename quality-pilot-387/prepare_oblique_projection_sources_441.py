"""Add six full-native public source crops in ±55° oblique headings.
Original training panoramas only, real building semantic mask, no generated
appearance. Preserve five existing east and actual day/night sources."""
import json,numpy as np,cv2,math
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387');out=p/'physical-sources-442-east';out.mkdir(exist_ok=True);old=json.load(open(p/'physical-sources-403/manifest.json'));poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];N=1536;Y,X=np.mgrid[:N,:N].astype('f4');f=.5/math.tan(math.radians(44));K=[f,f,.5,.5];rows=[]
for theta in [-55,55]:
 ang=math.radians(theta);fw=np.array([math.cos(ang),.055,math.sin(ang)]);fw/=np.linalg.norm(fw);right=np.array([-math.sin(ang),0,math.cos(ang)]);up=np.cross(right,fw);R=np.stack([right,-up,fw]);ray=np.stack([((X+.5)/N-.5)/f,((Y+.5)/N-.5)/f,np.ones_like(X)],-1)@R
 for z in [-175,30,229]:
  q=min(poses,key=lambda a:abs(a['cameraLocalM'][2]-z));local=ray@np.asarray(q['rotationCameraToWorld']);norm=np.linalg.norm(local,axis=-1);u=(np.arctan2(local[...,0],-local[...,2])%(2*np.pi))/(2*np.pi);v=.5-np.arcsin(np.clip(local[...,1]/norm,-1,1))/np.pi
  def sample(a,mode):return cv2.remap(a,(u*a.shape[1]-.5).astype('f4'),(v*a.shape[0]-.5).astype('f4'),mode,borderMode=cv2.BORDER_WRAP)
  I=np.asarray(Image.open(Path('full-originals',q['id']+'.jpg')).convert('RGB'));L=np.asarray(Image.open(Path('capture/train',q['id']+'-labels.png')));rgb=sample(I,cv2.INTER_CUBIC);lab=sample(L,cv2.INTER_NEAREST);slope=ray[...,1]/np.linalg.norm(ray[...,[0,2]],axis=-1);mask=np.isin(lab,[2,3])&(slope>-.04);mask=cv2.morphologyEx(mask.astype('u1'),cv2.MORPH_CLOSE,np.ones((3,3),'u1'))>0
  key=f'oblique-{"north" if theta<0 else "south"}-{len(rows)}';fn=out/(key+'.png');Image.fromarray(np.dstack([rgb,np.uint8(mask)*255])).save(fn,compress_level=4);r={'key':key,'mode':'dusk','photoId':q['id'],'sourceFile':str(fn),'cameraWorldM':q['cameraLocalM'],'rotationWorldToCamera':R.tolist(),'intrinsicsNormalized':K,'imageSize':[N,N],'source':'andreymaznyak / Mapillary CC BY-SA4.0','actualBuildingPixels':int(mask.sum()),'headingDegreesFromEast':theta,'limits':'Native original frozen training panorama crop; semantic building mask, sky subtraction next.'};rows.append(r);print(key,r['actualBuildingPixels'],flush=True)
old['sources']+=rows;(out/'manifest.json').write_text(json.dumps(old,indent=2))

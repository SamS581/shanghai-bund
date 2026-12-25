"""Direct training panorama crops for true South and East Customs House
clock and upper architectural landmarks. No reserved source input."""
import numpy as np,json,cv2,math
from pathlib import Path
from PIL import Image
cv2.setNumThreads(1)
p=Path('quality-pilot-387');out=p/'customs-south-clock-592';out.mkdir(exist_ok=True)
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];N=1200;y,x=np.mgrid[:N,:N].astype('f4');f=.5/math.tan(math.radians(35));rows=[]
for z in [135,155,175,205,235,265,285]:
 q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z));C=np.asarray(q['cameraLocalM']);T=np.array([-57,53,115]);fw=T-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);ray=np.stack([((x+.5)/N-.5)/f,((y+.5)/N-.5)/f,np.ones_like(x)],-1)@R;local=ray@np.asarray(q['rotationCameraToWorld']);norm=np.linalg.norm(local,axis=-1);u=np.arctan2(local[...,0],-local[...,2])%(2*np.pi)/(2*np.pi);v=.5-np.arcsin(np.clip(local[...,1]/norm,-1,1))/np.pi
 im=np.asarray(Image.open(Path('native-route-train',q['id']+'.jpg')).convert('RGB'));rgb=cv2.remap(im,(u*im.shape[1]-.5).astype('f4'),(v*im.shape[0]-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP);name=f'view-{z}';Image.fromarray(rgb).save(out/(name+'.jpg'),quality=95)
 rows.append({'key':name,'id':q['id'],'role':'train','cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'intrinsicsNormalized':[f,f,.5,.5],'imageSize':[N,N]})
(out/'manifest.json').write_text(json.dumps({'sources':rows},indent=2))

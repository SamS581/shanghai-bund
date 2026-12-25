"""Freeze foliage regions of the two reserved whole panoramas from semantic
class 8 (vegetation) and fixed western-side window. No tree tuning by holdout."""
import json,numpy as np,cv2,math
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387/south-holdout-469');rows=json.load(open(p/'cases.json'));poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};N=512;y,x=np.mgrid[:N,:N].astype('f4');f=.5/math.tan(math.radians(44));rep=[]
for q in rows:
 a=poses[q['photoId']];R=np.array(q['rotationWorldToCamera']);r=np.stack([((x+.5)/N-.5)/f,((y+.5)/N-.5)/f,np.ones_like(x)],-1)@R;v=r@np.array(a['rotationCameraToWorld']);norm=np.linalg.norm(v,axis=-1);u=np.arctan2(v[...,0],-v[...,2])%(2*np.pi)/(2*np.pi);y1=.5-np.arcsin(np.clip(v[...,1]/norm,-1,1))/np.pi;L=np.asarray(Image.open(Path('capture/holdout',q['photoId']+'-labels.png')));lab=cv2.remap(L,(u*L.shape[1]-.5).astype('f4'),(y1*L.shape[0]-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);mask=cv2.erode((lab==8).astype('u1'),np.ones((3,3),'u1'))>0;mask&=(x>280)&(y<370);Image.fromarray(mask.astype('u1')*255).save(p/(q['key']+'-foliage-mask.png'));rep.append({'case':q['key'],'pixels':int(mask.sum())})
(p/'mature-tree-mask-report.json').write_text(json.dumps(rep,indent=2));print(rep)

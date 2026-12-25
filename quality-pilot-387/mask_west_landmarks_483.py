"""Native landmark crop masks derived from training panorama semantic labels.
Exact geometry ID/depth gating applied after corrected physical geometry."""
import json,numpy as np,cv2
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387/west-landmarks-483');m=json.load(open(p/'manifest.json'));poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};N=1024;y,x=np.mgrid[:N,:N].astype('f4');rows=[]
for q in m['sources']:
 a=poses[q['photoId']];fx,fy,cx,cy=q['intrinsicsNormalized'];R=np.array(q['rotationWorldToCamera']);ray=np.stack([((x+.5)/N-cx)/fx,((y+.5)/N-cy)/fy,np.ones_like(x)],-1)@R;local=ray@np.array(a['rotationCameraToWorld']);norm=np.linalg.norm(local,axis=-1);u=np.arctan2(local[...,0],-local[...,2])%(2*np.pi)/(2*np.pi);v=.5-np.arcsin(np.clip(local[...,1]/norm,-1,1))/np.pi;L=np.asarray(Image.open(Path('capture/train',q['photoId']+'-labels.png')));l=cv2.remap(L,(u*L.shape[1]-.5).astype('f4'),(v*L.shape[0]-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 mask=np.isin(l,[2,3])&(ray[...,1]>.15);mask=cv2.morphologyEx(mask.astype('u1'),cv2.MORPH_CLOSE,np.ones((3,3),'u1'))>0
 I=np.asarray(Image.open(p/(q['key']+'.jpg')).convert('RGB'));f=p/(q['key']+'.png');Image.fromarray(np.dstack([I,mask.astype('u1')*255])).save(f,compress_level=4);q['sourceFile']=str(f);q['mode']='dusk';q['actualBuildingPixels']=int(mask.sum());rows.append(q)
(p/'manifest.json').write_text(json.dumps({'sources':rows},indent=2));print('actual masked pixels',sum(q['actualBuildingPixels'] for q in rows))

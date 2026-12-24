"""Fixed independent cross-time region masks using only previously calibrated
public whole-photo holdouts for evaluation; no private source information."""
import json,math,numpy as np,cv2,struct
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt
cv2.setNumThreads(1)
out=Path('longitudinal-time-qa-255');out.mkdir(exist_ok=True)
m=json.load(open('longitudinal-native-252/manifest.json'));O=np.asarray(m['worldOriginM']);P=np.load('longitudinal-native-252/initial.npz')['means']+O;G=json.load(open('bund-progress/data/reconstruction/photoreal-daylight-and-rigid-georef.json'))['rigidAlignment']['results'];rows=[]
for mode,root in [('day',Path('daytime-prepared/day')),('night',Path('nighttime-prepared/night'))]:
 mm=json.load(open(root/'manifest.json'));g=G[mode];W=np.asarray(g['worldFromRelativeModel']);pivot=np.asarray(g['pivotWorldM']);w,h=mm['size']
 with open(root/'train/sparse/0/cameras.bin','rb') as fp:_,_,_,_,_,fx,fy,cx,cy=struct.unpack('<QiiQQ4d',fp.read(64))
 S=512;F=fy*S/h
 for q in mm['views']:
  if q['role']!='holdout':continue
  R=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix()@W.T;C=pivot+W@(np.array(q['cameraWorldM'])-pivot);pc=(P-C)@R.T;z=pc[:,2];u=np.rint(pc[:,0]/np.maximum(z,.1)*F+S/2-.5).astype(int);v=np.rint(pc[:,1]/np.maximum(z,.1)*F+S/2-.5).astype(int);good=(z>80)&(u>=0)&(u<S)&(v>=0)&(v<S);s=np.zeros((S,S),np.uint8);s[v[good],u[good]]=1
  if not s.any():continue
  box=((w-h)//2,0,(w+h)//2,h);im=Image.open(root/'holdout/images'/q['name']).convert('RGB').crop(box).resize((S,S),Image.Resampling.LANCZOS);rgb=np.asarray(im,np.float32)/255;mask=np.asarray(Image.open(root/'holdout/masks'/(q['photoId']+'.png')).convert('L').crop(box).resize((S,S),Image.Resampling.NEAREST))>128;lum=rgb.mean(-1);sat=rgb.max(-1)-rgb.min(-1);green=rgb[...,1]>np.maximum(rgb[...,0],rgb[...,2])+.08
  plausible=(lum>.10)&~((lum>.69)&(sat<.14))&~green if mode=='day' else (lum>.07)&~green
  fixed=(distance_transform_edt(~s.astype(bool))<=5)&mask&plausible;fixed=cv2.erode(fixed.astype(np.uint8),np.ones((3,3),np.uint8))>0
  if fixed.sum()<100:continue
  id=q['photoId'];im.save(out/(id+'-reference.jpg'),quality=97);Image.fromarray(fixed.astype(np.uint8)*255).save(out/(id+'-mask.png'))
  rows.append({'id':id,'mode':mode,'view':{'quatWXYZ':Rotation.from_matrix(R).as_quat()[[3,0,1,2]].tolist(),'cameraWorldM':C.tolist(),'name':id},'fov':math.degrees(2*math.atan(h/(2*fy))),'maskPixels':int(fixed.sum())})
json.dump(rows,open(out/'longitudinal-time-cases.json','w'),indent=2);print([(q['mode'],q['id'],q['maskPixels']) for q in rows])

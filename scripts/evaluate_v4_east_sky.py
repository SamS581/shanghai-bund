"""Compare strict-east actual GPU results to previous two exact WebGL variants
and frozen held-out reference. Also measure sky pixels excluded from static scoring."""
import numpy as np,json,cv2,argparse
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
a=argparse.ArgumentParser();a.add_argument('actual',type=Path);args=a.parse_args()
p=args.actual;before=Path('actual-qa242/static-results');q=Path('east-qa-inputs');poses={x['id']:x for x in json.load(open('capture/poses.json'))['poses']}
rows=[];W=512
for c in json.load(open(q/'east-cases.json')):
 id=c['id'];target=np.asarray(Image.open(q/(id+'-ref.jpg')).convert('RGB'),float)/255;mask=np.asarray(Image.open(q/(id+'-mask.png')))>128;row={'id':id,'staticPixels':int(mask.sum())}
 f=W/2/np.tan(np.deg2rad(c['fov']/2));x,y=np.meshgrid((np.arange(W,dtype=np.float32)+.5-W/2)/f,(np.arange(W,dtype=np.float32)+.5-W/2)/f);R=Rotation.from_quat(np.array(c['view']['quatWXYZ'])[[1,2,3,0]]).as_matrix();v=(np.stack([x,y,np.ones_like(x)],-1)@R)@np.array(poses[id]['rotationCameraToWorld']);n=np.linalg.norm(v,axis=-1);l=np.asarray(Image.open('capture/holdout/'+id+'-labels.png'));u=(np.arctan2(v[...,0],-v[...,2])%(2*np.pi)*l.shape[1]/(2*np.pi)-.5).astype(np.float32);t=((.5-np.arcsin(np.clip(v[...,1]/n,-1,1))/np.pi)*l.shape[0]-.5).astype(np.float32);lab=cv2.remap(l,u,t,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);sky=cv2.erode(np.uint8(lab==10)*255,np.ones((7,7),np.uint8))>128
 frames=[before/(id+'-east-before.png'),p/(id+'-east-after.png')];base=np.asarray(Image.open(frames[0]).convert('RGB'),float)/255
 for mode,fp in zip(['baseline','v4'],frames):
  im=np.asarray(Image.open(fp).convert('RGB'),float)/255;row[mode]=float(np.abs(im-target)[mask].mean());row[mode+'Sky']=float(np.abs(im-target)[sky].mean());row[mode+'SkyChangedPixels']=int((np.max(abs(im-base),axis=-1)[sky]>.05).sum())
 rows.append(row);print(row)
avg={k:float(np.mean([r[k] for r in rows])) for k in ['baseline','v4','baselineSky','v4Sky']}
print(avg);json.dump({'views':rows,'aggregate':avg},open('east242-sky-eval.json','w'),indent=2)

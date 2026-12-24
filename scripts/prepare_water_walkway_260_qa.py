"""Actual independent source comparison masks. Moving water compares
aggregate texture statistics (not identical wave positions). Owner source
images stay private; only case pose is sent to authorized laptop QA."""
import json,math,numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
cv2.setNumThreads(1);out=Path('water-walkway-260-qa');out.mkdir(exist_ok=True);cases=[]
# Existing independently selected owner water-only polygon, from middle
# shoreline photo withheld for color. Source calibration used all five.
root=Path('owner-day-native-private-248');q=next(q for q in json.load(open(root/'manifest.json'))['views'] if q['role']=='holdout');w,h=q['size'];K=np.array(q['K']);box=((w-h)//2,0,(w+h)//2,h)
im=Image.open(root/'holdout/images'/q['name']).convert('RGB');im.crop(box).resize((512,512),Image.Resampling.LANCZOS).save(out/'day-owner-private-water-ref.jpg',quality=96)
poly=np.zeros((h,w),np.uint8);cv2.fillPoly(poly,[np.rint(np.asarray([(.04,.76),(.43,.76),(.43,.805),(.04,.805)])*[w,h]).astype(np.int32)],255);mask=Image.fromarray(poly).crop(box).resize((512,512),Image.Resampling.NEAREST);mask.save(out/'day-owner-private-water-mask.png');cases.append({'id':'day-owner-private-water','mode':'day','view':{'name':'day-owner-private-water','quatWXYZ':q['quatWXYZ'],'cameraWorldM':q['cameraWorldM']},'fov':math.degrees(2*math.atan(h/(2*K[1,1]))),'kind':'water','overcast':False})
r=json.load(open('bund-progress/data/reconstruction/mapillary-route-490.json'));C=np.asarray([p['pose']['cameraLocalM'] for p in r['views']]);C=C[np.argsort(C[:,2])]
def center(z):return np.interp(z,C[:,2],C[:,0])
def ground(x,z):
 a,b,c=r['ground']['planeYXZ'];y=a*x+b*z+c
 for band in r['ground'].get('planeBands',[]):
  a,b,c=band['planeYXZ'];l,h=band['blendZ'];v=np.clip((z-l)/(h-l),0,1);s=v*v*(3-2*v);y=y*(1-s)+(a*x+b*z+c)*s
 return y
def proj(a,w,h):
 d=np.linalg.norm(a,axis=-1);return ((np.arctan2(a[...,0],-a[...,2])%(2*np.pi))*w/(2*np.pi)-.5).astype(np.float32),((.5-np.arcsin(np.clip(a[...,1]/np.maximum(d,1e-8),-1,1))/np.pi)*h-.5).astype(np.float32)
S=512;F=S/2/np.tan(np.deg2rad(44));xx,yy=np.meshgrid((np.arange(S)+.5-S/2)/F,(np.arange(S)+.5-S/2)/F);ps=json.load(open('capture/poses.json'))['poses'];ph=[v for v in ps if v['role']=='holdout' and 170<=v['cameraLocalM'][2]<=270]
for q in ph:
 for heading in [0,180]:
  h,t=np.deg2rad([heading,-25]);front=np.array([np.cos(t)*np.sin(h),np.sin(t),-np.cos(t)*np.cos(h)]);right=np.array([np.cos(h),0,np.sin(h)]);up=np.cross(right,front);M=np.stack([right,-up,front]);ray=front+xx[...,None]*right-yy[...,None]*up;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);c=np.array(q['cameraLocalM']);Q=np.asarray(q['rotationCameraToWorld']);lab=np.asarray(Image.open(Path('capture/holdout')/(q['id']+'-labels.png')));u,v=proj(ray@Q,*lab.shape[1::-1]);l=cv2.remap(lab,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);D=(ground(c[0],c[2])-c[1])/np.minimum(ray[...,1],-.001)
  for _ in range(3):
   P=c+ray*D[...,None];D=(ground(P[...,0],P[...,2])-c[1])/np.minimum(ray[...,1],-.001)
  P=c+ray*D[...,None];mask=np.isin(l,[0,1,9])&(ray[...,1]<-.055)&(D>1.5)&(D<15)&(abs(P[...,0]-center(P[...,2]))<2.6);mask=cv2.erode(np.uint8(mask),np.ones((5,5),np.uint8))>0
  if mask.sum()<1000:continue
  im=np.asarray(Image.open(Path('full-originals')/(q['id']+'.jpg')).convert('RGB'));u,v=proj(ray@Q,*im.shape[1::-1]);rgb=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);id=q['id']+'-'+str(heading);Image.fromarray(rgb).save(out/(id+'-ref.jpg'),quality=97);Image.fromarray(np.uint8(mask)*255).save(out/(id+'-mask.png'));cases.append({'id':id,'mode':'dusk','view':{'name':id,'quatWXYZ':Rotation.from_matrix(M).as_quat()[[3,0,1,2]].tolist(),'cameraWorldM':c.tolist()},'fov':88,'kind':'pavement','maskPixels':int(mask.sum())})
json.dump(cases,open(out/'water-walkway-cases.json','w'),indent=2);print([(q['id'],q['kind'],q.get('maskPixels')) for q in cases])

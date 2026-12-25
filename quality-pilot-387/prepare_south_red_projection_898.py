"""Native red façade crops restricted to building surface (training only).
Fixed primary source and fallback holes on the physical solid geometry,
exclude lighting poles, foliage and adjacent buildings. No holdout fitting."""
from pathlib import Path
from PIL import Image
import numpy as np,cv2,json
cv2.setNumThreads(1);d=Path('quality-pilot-387/south-red-facade-864');p=d/'native-895';M={int(q['key'].split('-')[1]):q for q in json.load(open(p/'manifest-private.json'))['sources']};pose={q['id']:q for q in json.load(open('capture/poses.json'))['poses']}
# Polygons based on the native source-only façade extent/cornice.
poly={230:[(269,300),(353,285),(730,287),(836,338),(830,628),(285,626)],241:[(267,304),(373,286),(698,287),(818,338),(815,628),(288,627)],251:[(250,314),(357,290),(700,291),(795,343),(788,626),(265,627)],260:[(252,316),(359,290),(700,293),(792,348),(788,618),(252,626)]}
out=[];W,H=1152,864;yy,xx=np.mgrid[:H,:W]
for k,polypts in poly.items():
 q=M[k];f=q['focalPx'];ray=np.stack([(xx+.5-W/2)/f,(yy+.5-H/2)/f,np.ones_like(xx)],-1);ray/=np.linalg.norm(ray,axis=-1,keepdims=True);a=ray@np.array(q['rotationWorldToCamera'])@np.array(pose[q['sourceId']]['rotationCameraToWorld']);u=np.mod(np.arctan2(a[...,0],-a[...,2])/(2*np.pi),1);v=.5-np.arcsin(np.clip(a[...,1],-1,1))/np.pi
 L=np.asarray(Image.open(Path('capture/train')/(q['sourceId']+'-labels.png')));sem=cv2.remap(L,(u*L.shape[1]-.5).astype('f4'),(v*L.shape[0]-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 im=np.asarray(Image.open(p/f'view-{k}.jpg').convert('RGB'));mask=np.zeros((H,W),'u1');cv2.fillPoly(mask,[np.array(polypts,'i4')],255);mask[~np.isin(sem,[2,6,7])]=0
 if k==241:cv2.rectangle(mask,(525,438),(590,760),0,-1)
 if k==251:cv2.rectangle(mask,(715,420),(770,750),0,-1)
 mask[yy>625]=0;mask=cv2.erode(mask,np.ones((5,5),'u1'))
 file=f'front-{k}-898-rgba.png';Image.fromarray(np.dstack([im,mask])).save(p/file);out.append(q|{'file':file,'maskedPixels':int((mask>0).sum())})
(p/'projection-898-private.json').write_text(json.dumps(out,indent=2));(p/'projection-898-public.json').write_text(json.dumps({'trainingViews':[q['key'] for q in out],'maskPixels':[q['maskedPixels'] for q in out],'limits':'Fixed training source camera projection on 3D modeled front and roof; no whole-photo holdout, excludes semantically non-building and explicit foreground masks. Actual test required.'},indent=2));print([(q['key'],q['maskedPixels']) for q in out])

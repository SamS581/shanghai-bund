"""Aggregate anonymous person-mask coverage in a fixed projected river-side
terrace volume. Original training photographs only, no person identity,
trajectory, or count claimed from connected semantic components."""
import numpy as np,json,cv2,math
from pathlib import Path
from PIL import Image
cv2.setNumThreads(1);p=Path('quality-pilot-387');rows=[];W=768;f=W/2/math.tan(math.radians(95)/2);c=np.array([math.cos(math.radians(20)),-math.sin(math.radians(20)),0.]);rt=np.array([0.,0.,1.]);R=np.stack([rt,np.cross(c,rt),c]);V,U=np.mgrid[:W,:W];ray=np.stack([(U+.5-W/2)/f,(V+.5-W/2)/f,np.ones_like(U)],-1)@R
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train' and -95.5<q['cameraLocalM'][2]<-54]
for q in poses:
 C=np.array(q['cameraLocalM']);id=q['id'];L=np.array(Image.open(Path('capture/train')/(id+'-labels.png')));r=ray@np.asarray(q['rotationCameraToWorld']);norm=np.linalg.norm(r,axis=-1);h,w=L.shape;u=(np.arctan2(r[...,0],-r[...,2])%(2*np.pi))*w/(2*np.pi)-.5;v=(.5-np.arcsin(np.clip(r[...,1]/norm,-1,1))/np.pi)*h-.5;L=cv2.remap(L,u.astype('f4'),v.astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 # View-local 12m stretch of the observed terrace and narrow upper edge.
 z0=max(-92.59,C[2]-6);z1=min(-55.93,C[2]+6);mask=np.zeros((W,W),np.uint8)
 for xl,xh,yl,yh in [(5.6,6.6,-2.15,-.1),(6.6,11.5,-5.0,-.8)]:
  X=np.array([[x,y,z] for x in [xl,xh] for y in [yl,yh] for z in [z0,z1]]);P=(X-C)@R.T;P=P[P[:,2]>0.1];uv=P[:,:2]/P[:,2:3]*f+W/2
  if len(uv)>=3:cv2.fillConvexPoly(mask,cv2.convexHull(np.round(uv).astype('int32')),255)
 good=mask>0;n=int(good.sum());person=(L==11)&good
 if n>1000:rows.append({'cameraStation':float(C[2]),'regionPixels':n,'personLabelPixels':int(person.sum()),'fraction':float(person.sum()/n)})
rep={'trainingViews':len(rows),'medianPersonMaskFraction':float(np.median([r['fraction'] for r in rows])),'p75PersonMaskFraction':float(np.quantile([r['fraction'] for r in rows],.75)),'viewRange':[float(min(r['fraction'] for r in rows)),float(max(r['fraction'] for r in rows))],'limits':'Aggregate semantic person occupancy of fixed projected world volume, not head count, per-person position or separation of upper/lower depth. Variable occlusion. Do not use as exact density.'}
(p/'terrace-crowd-566-occupancy-public.json').write_text(json.dumps(rep,indent=2));(p/'terrace-crowd-566-occupancy-private.json').write_text(json.dumps(rows,indent=2));print(rep)

"""Source-only native photographic corner-pier strip at the intersection
of the measured front and new south planes. The blank return visible in
907 is not final. Unobserved pixels remain transparent."""
from pathlib import Path
import cv2,numpy as np,json
from PIL import Image
cv2.setNumThreads(1);p=Path('quality-pilot-387');d=p/'hsbc-south-flank-903';f=json.load(open(p/'hsbc-front-646/portico-fit-647-private.json'));s=json.load(open(d/'atlas-905-public.json'));C=np.array(f['centerXZ']);a=np.deg2rad(f['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);T=np.array([np.sin(a),-np.cos(a)]);corner=np.array(s['frontCornerXZ']);lo=float((corner-C)@T)-.05;hi=-39.8;bottom=-2.25;top=25.48;W,H=384,1200
u,v=np.meshgrid(np.linspace(lo,hi,W),np.linspace(top,bottom,H));xz=C+u[...,None]*T;X=np.stack([xz[...,0],v,xz[...,1]],-1)
M={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']};poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};keys=[244,256,268,280,292]
rgb=[];ok=[]
for k in keys:
 q=M[k];po=poses[q['sourceId']];ray=X-np.array(po['cameraLocalM']);dist=np.linalg.norm(ray,axis=-1);r=ray@np.array(po['rotationCameraToWorld']);lon=np.mod(np.arctan2(r[...,0],-r[...,2])/(2*np.pi),1.);lat=.5-np.arcsin(np.clip(r[...,1]/dist,-1,1))/np.pi
 im=np.asarray(Image.open(Path('native-route-train')/(q['sourceId']+'.jpg')).convert('RGB'));h,w=im.shape[:2];arr=cv2.remap(im,(lon*w-.5).astype('f4'),(lat*h-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)
 labels=np.asarray(Image.open(Path('capture/train')/(q['sourceId']+'-labels.png')));l=labels[np.clip((lat*labels.shape[0]).astype(int),0,labels.shape[0]-1),(lon*labels.shape[1]).astype(int)%labels.shape[1]]
 valid=np.isin(l,[2,6,7]);valid=cv2.erode(valid.astype('u1'),np.ones((5,5),'u1'))>0
 rgb.append(arr);ok.append(valid)
A=np.stack(rgb).astype('f4');V=np.stack(ok);n=V.sum(0);score=np.zeros(V.shape,'f4')
for i in range(len(keys)):
 for j in range(len(keys)):
  if i!=j:score[i]+=np.minimum(np.abs(A[i]-A[j]).mean(-1),75)*V[j]
 score[i]/=np.maximum(n-1,1);score[i]+=i*.7;score[i,~V[i]]=1e5
out=np.take_along_axis(A,score.argmin(0)[None,...,None],axis=0)[0].astype('u1');valid=n>=2
Image.fromarray(np.dstack([out,valid.astype('u1')*255])).save(d/'dusk-front-corner-926-rgba.png');rep={'centerXZ':C.tolist(),'frontNormalXZ':E.tolist(),'frontAxisXZ':T.tolist(),'alongRangeM':[lo,hi],'heightRangeM':[bottom,top],'observedCoverage':float(valid.mean()),'sourceViews':keys,'limits':'Fixed source-trained thin masonry strip only; actual rendered correction not yet tested. No whole-photo holdout color use.'};(d/'corner-926-public.json').write_text(json.dumps(rep,indent=2));print(rep)

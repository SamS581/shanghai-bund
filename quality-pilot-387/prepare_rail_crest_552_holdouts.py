"""Freeze heldout camera tests by training correction support, not heldout score."""
from pathlib import Path
import json,numpy as np,math
from PIL import Image,ImageDraw
from scipy.ndimage import binary_dilation
p=Path('quality-pilot-387');out=p/'rail-crest-552-qa';out.mkdir(exist_ok=True);D=np.load(p/'rail-crest-549-private.npz');z,x,y,dx,ok=[D[k] for k in ['z','baseX','baseY','offset','trainSupport']]
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'];cand=sorted(poses,key=lambda q:-int((ok&(abs(z-q['cameraLocalM'][2])<10)).sum()));selected=[]
for q in cand:
 if not any(abs(q['cameraLocalM'][2]-a['cameraLocalM'][2])<25 for a in selected):selected.append(q)
 if len(selected)==3:break
W=512;f=W/2/math.tan(math.radians(95)/2);center=np.array([math.cos(math.radians(20)),-math.sin(math.radians(20)),0.]);right=np.array([0.,0.,1.]);down=np.cross(center,right);R=np.stack([right,down,center]);V,U=np.mgrid[0:W,0:W];ray=np.stack([(U+.5-W/2)/f,(V+.5-W/2)/f,np.ones_like(U)],-1)@R
cases=[]
for q in selected:
 C=np.array(q['cameraLocalM']);r=ray@np.array(q['rotationCameraToWorld']);n=np.linalg.norm(r,axis=-1)
 def remap(A):
  h,w=A.shape[:2];u=(np.arctan2(r[...,0],-r[...,2])%(2*np.pi))*w/(2*np.pi)-.5;v=(.5-np.arcsin(np.clip(r[...,1]/n,-1,1))/np.pi)*h-.5
  return A[np.clip(np.rint(v).astype(int),0,h-1),np.rint(u).astype(int)%w]
 label=f'{C[2]:.2f}-holdout';I=remap(np.array(Image.open(Path('native-route-holdout')/(q['id']+'.jpg')).convert('RGB')));L=remap(np.array(Image.open(Path('capture/holdout')/(q['id']+'-labels.png'))));Image.fromarray(I).save(out/(label+'-reference.png'))
 mask=Image.new('L',(W,W));draw=ImageDraw.Draw(mask)
 # Fixed union of narrow projections before and candidate (not tuned on
 # heldout colors). Exclude temporary objects using existing frozen masks.
 for d in [np.zeros_like(dx),dx]:
  pts=np.stack([x+d,y,z],-1);a=(pts-C)@R.T;uv=np.stack([a[:,0]*f/np.maximum(a[:,2],.01)+W/2,a[:,1]*f/np.maximum(a[:,2],.01)+W/2],-1)
  vis=(a[:,2]>1)&(abs(z-C[2])<15)&binary_dilation(ok,iterations=2)&(uv[:,0]>=0)&(uv[:,0]<W)&(uv[:,1]>=0)&(uv[:,1]<W)
  for i in np.flatnonzero(vis):xx,yy=uv[i];draw.rectangle((xx-5,yy-7,xx+5,yy+7),fill=255)
 ms=(np.array(mask)>0)&(~np.isin(L,[11,12,13,14,15,16,17,18,255]));Image.fromarray(np.uint8(ms)*255).save(out/(label+'-mask.png'));cases.append(dict(label=label,C=C.tolist(),RworldToCamera=R.tolist(),focalPx=f,size=W,maskPixels=int(ms.sum()),trainSupportNearby=int((ok&(abs(z-C[2])<10)).sum())))
(out/'cases-private.json').write_text(json.dumps(cases,indent=2));print([(q['label'],q['maskPixels'],q['trainSupportNearby']) for q in cases])

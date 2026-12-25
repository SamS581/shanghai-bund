"""Audit actual rendered sky against world-aligned source sky map, not a
texture-only metric. Compare coordinate transforms to diagnose renderer
mapping and global time/exposure mismatch. Does not fit from holdouts."""
import cv2,numpy as np,json
from PIL import Image
from pathlib import Path
cv2.setNumThreads(1)
p=Path('quality-pilot-387');q=p/'north-architecture-581-actual';poses={r['id']:r for r in json.load(open('capture/poses.json'))['poses'] if r['role']=='holdout'};cases=json.load(open(q/'cases-private.json'))['cases'];N=640;y,x=np.mgrid[:N,:N].astype('f4');rows=[]
for case in cases:
 f=N/(2*np.tan(np.radians(case['fov'])/2));r=np.stack(((x+.5-N/2)/f,(y+.5-N/2)/f,np.ones_like(x)),axis=-1)@np.array(case['rotationWorldToCamera']);r/=np.linalg.norm(r,axis=-1,keepdims=True)
 local=r@np.array(poses[case['sourceID']]['rotationCameraToWorld']);lon=(np.arctan2(local[...,0],-local[...,2])%(2*np.pi))/(2*np.pi);lat=.5-np.arcsin(local[...,1])/np.pi;L=np.array(Image.open(Path('capture/holdout')/(case['sourceID']+'-labels.png')));lab=cv2.remap(L,(lon*L.shape[1]-.5).astype('f4'),(lat*L.shape[0]-.5).astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 mask=(cv2.erode((lab==10).astype('u1'),np.ones((9,9),'u1'))>0)&(y<185);A=np.array(Image.open(q/(case['key']+'-ref.jpg')).convert('RGB'))/255.;B=np.array(Image.open(q/'candidate'/(case['key']+'-oidn.png')).convert('RGB'))/255.
 u=(np.arctan2(r[...,0],-r[...,2])%(2*np.pi))/(2*np.pi);v=.5-np.arcsin(r[...,1])/np.pi
 record={'case':case['key'],'actualRenderSkyRGBMAE':float(abs(A[mask]-B[mask]).mean()),'trueSkyMean':A[mask].mean(0).tolist(),'renderSkyMean':B[mask].mean(0).tolist(),'maps':[]}
 for fname in ['dusk-sky-global-485.png','dusk-sky-consensus.png']:
  im=np.array(Image.open(p/fname).convert('RGB'))/255.;h,w=im.shape[:2];cand=[]
  for sign in [1,-1]:
   for shift in np.arange(0,1,1/32):
    X=cv2.remap(im,(((sign*u+shift)%1)*w-.5).astype('f4'),(v*h-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);err=float(abs(X[mask]-B[mask]).mean());true=float(abs(X[mask]-A[mask]).mean());cand.append((err,true,sign,float(shift)))
  cand.sort();exact=next(a for a in cand if a[2:]==(1,0.))
  record['maps'].append({'file':fname,'bestRenderMatch':cand[0],'worldAlignedMatch':exact})
 rows.append(record)
(p/'sky-direction-591-audit.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))

"""Freeze whole-photo held-out source crops, person masks and conservative
projected walk envelope volume of the same camera poses. No person identities
or tracking. This is an aggregate occupancy evaluation, not head count."""
import json,numpy as np,cv2
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387');d=p/'route-crowd-990';E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);m=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']
P=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']!='train'];W,H=640,320;F=W/(2*np.tan(np.deg2rad(54)));yy,xx=np.mgrid[:H,:W];ray=np.stack(((xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)),axis=-1)
def ground(x,z):
 a,b,c=m['planeYXZ'];y=a*x+b*z+c
 for q in m['planeBands']:
  lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);a,b,c=q['planeYXZ'];y=y*(1-t)+(a*x+b*z+c)*t
 return y
rows=[]
for key,station,sign in [('north-reserve',-82.5,-1),('south-reserve',229.2,1)]:
 q=min(P,key=lambda q:abs(q['cameraLocalM'][2]-station));C=np.array(q['cameraLocalM']);fw=np.array([-.14,.12,sign]);fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw])
 v=ray@R;v=v@np.array(q['rotationCameraToWorld']);v/=np.linalg.norm(v,axis=-1,keepdims=True)
 U=np.mod(np.arctan2(v[...,0],-v[...,2])/(2*np.pi),1.);V=.5-np.arcsin(np.clip(v[...,1],-1,1))/np.pi
 A=np.asarray(Image.open(Path('native-route-holdout')/(q['id']+'.jpg')).convert('RGB'));h,w=A.shape[:2];im=cv2.remap(A,(U*w-.5).astype('f4'),(V*h-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 lab=np.asarray(Image.open(Path('capture/holdout')/(q['id']+'-labels.png')));h,w=lab.shape;L=lab[np.clip((V*h).astype(int),0,h-1),(U*w).astype(int)%w];person=np.isin(L,[11,12])
 roi=np.zeros((H,W),np.uint8)
 for k in np.arange(4,42,2):
  z0=C[2]+sign*k;z1=C[2]+sign*(k+2)
  if min(z0,z1)<E[0,0] or max(z0,z1)>E[-1,0]:continue
  Q=[]
  for z in [z0,z1]:
   c=np.interp(z,E[:,0],E[:,1]);a=np.interp(z,E[:,0],E[:,2]);b=np.interp(z,E[:,0],E[:,3])
   for x in [c+a,c+b]:
    for y in [ground(x,z),ground(x,z)+1.9]:Q.append([x,y,z])
  r=(np.array(Q)-C)@R.T;u=r[:,:2]/np.maximum(r[:,2,None],.1)*F+[W/2-.5,H/2-.5]
  cv2.fillConvexPoly(roi,cv2.convexHull(np.rint(u).astype('i4')),255)
 M=roi>0;assert M.sum()>1500
 Image.fromarray(im).save(d/(key+'-native-993-private.png'));Image.fromarray(person.astype('u1')*255).save(d/(key+'-people-993-private.png'));Image.fromarray(roi).save(d/(key+'-roi-993-private.png'))
 rows.append({'key':key,'cameraWorldM':C.tolist(),'R':R.tolist(),'resolution':[W,H],'fovDeg':108,'roiPixels':int(M.sum()),'sourcePersonPixels':int((person&M).sum()),'sourceOccupancy':float(person[M].mean()),'role':'whole-photo-holdout'})
(d/'crowd-holdouts-993-private.json').write_text(json.dumps(rows,indent=2));print(rows)

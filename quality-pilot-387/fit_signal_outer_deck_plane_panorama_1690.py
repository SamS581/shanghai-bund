"""Bounded full-panorama source consistency sweep, uint8 images retained
memory-efficiently; sample only queried rays. No image crop clipping.
"""
import numpy as np,json
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates,distance_transform_edt
from itertools import combinations
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-outer-deck-1690';O.mkdir(exist_ok=True)
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=D['C'],D['R'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'))
X,Z=np.meshgrid(np.arange(213.2,218.1,.15),np.arange(529.1,536.1,.15));xz=np.stack([X.ravel(),Z.ravel()],1);ys=np.arange(-4.4,-2.59,.05);P=np.stack([np.c_[xz[:,0],np.full(len(xz),y),xz[:,1]]for y in ys],0).astype(np.float32);shape=P.shape[:2];P=P.reshape(-1,3)
train=[63,66,67,68,69];reserve=[64,65];samples={}
for i in train+reserve:
 p=J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg";im=np.asarray(Image.open(p).convert('RGB'));h,w=im.shape[:2];q=P-C[i];loc=q@R[i];loc/=np.linalg.norm(loc,axis=1,keepdims=True);theta=np.arctan2(loc[:,0],-loc[:,2])%(2*np.pi);el=np.arcsin(np.clip(loc[:,1],-1,1));x=theta/(2*np.pi)*w-.5;y=np.clip((.5-el/np.pi)*h-.5,0,h-1);x0=np.floor(x).astype(int);y0=np.floor(y).astype(int);dx=(x-x0)[:,None];dy=(y-y0)[:,None];x1=(x0+1)%w;x0=x0%w;y1=np.minimum(y0+1,h-1)
 rgb=((1-dx)*(1-dy)*im[y0,x0]+dx*(1-dy)*im[y0,x1]+(1-dx)*dy*im[y1,x0]+dx*dy*im[y1,x1]).astype(np.float32)/255
 del im
 lab=np.asarray(Image.open(J/'west-full-masks-1564'/f'camera-{i:02d}-labels.png'));lh,lw=lab.shape;dist=distance_transform_edt((lab==0)|(lab==1));m=map_coordinates(dist,((.5-el/np.pi)*lh-.5,theta/(2*np.pi)*lw-.5),order=1,mode='wrap');ok=(m>1.0)&(rgb.max(1)-rgb.min(1)<.22)&(rgb.mean(1)>.12)&(rgb.mean(1)<.94)&(np.linalg.norm(q,axis=1)<45)
 samples[i]=(rgb.reshape(*shape,3),ok.reshape(shape));print('camera',i,'support',int(ok.sum()),flush=True)
rows=[]
for n,y in enumerate(ys):
 def compare(pairs):
  errors=[]
  for j,k in pairs:
   a,m=samples[j];b,u=samples[k];mask=m[n]&u[n];errors.extend(np.abs(a[n,mask]-b[n,mask]).mean(1).tolist())
  return len(errors),float(np.median(errors))if errors else None,int((np.array(errors)<.075).sum())
 t=compare(combinations(train,2));v=compare([(j,k)for j in train for k in reserve]);rows.append({'Y':float(y),'trainingPairs':t[0],'trainMedianRGB':t[1],'trainAgree075':t[2],'reservePairs':v[0],'reserveMedianRGB':v[1],'reserveAgree075':v[2]})
r={'train':train,'reserve':reserve,'regionXZ':[[float(xz[:,0].min()),float(xz[:,1].min())],[float(xz[:,0].max()),float(xz[:,1].max())]],'gridPoints':len(xz),'rows':rows,'limits':'Full panorama ray samples and coarse independent semantic ground masks. Counts and median color agreement are provisional fit evidence; not surveyed grades or certified access.'};(O/'panorama-height-sweep-public.json').write_text(json.dumps(r,indent=2));print('train top',sorted(rows,key=lambda q:-q['trainAgree075'])[:5]);print('reserve top',sorted(rows,key=lambda q:-q['reserveAgree075'])[:5])

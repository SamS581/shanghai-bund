"""Rectify measured guard plane in three source-fitting photographs to
inspect visible dark member bands. Independent source57 excluded. The
rectification is appearance evidence only; occlusion and backgrounds remain."""
from pathlib import Path
import cv2,numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];D=json.loads((R/'northern-landward-stair-rail-fit-private.json').read_text())
top=np.array([D[k]['point'] for k in ('topLeft','topRight')]);base=np.array([D[k]['point'] for k in ('baseLeft','baseRight')]);W,H=680,128
t=np.linspace(0,1,W);f=np.linspace(1,0,H);u,v=np.meshgrid(t,f);B=(1-u[...,None])*base[0]+u[...,None]*base[1];T=(1-u[...,None])*top[0]+u[...,None]*top[1];P=B+v[...,None]*(T-B)
rows=[];out=[]
for i in (54,55,56):
 im=cv2.imread(str(R/f'northern-lawn-landward-training{i}-private.jpg'));assert im is not None
 d=(P-C[i])@A.T;uv=(d[...,:2]/d[...,2,None]*K[0,0]+K[:2,2])*np.array([im.shape[1]/1500,im.shape[0]/1125])
 xy=uv.astype(np.float32);a=cv2.remap(im,xy[:,:,0],xy[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0));ok=(xy[:,:,0]>=0)&(xy[:,:,0]<im.shape[1]-1)&(xy[:,:,1]>=0)&(xy[:,:,1]<im.shape[0]-1)&(d[:,:,2]>0)
 a[~ok]=[80,15,80];out.append(a);l=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)/255
 prof=[]
 for j in range(H):
  m=ok[j]&(t>.08)&(t<.92)
  prof.append(float(np.median(l[j,m])) if m.sum()>80 else None)
 rows.append({'sourceRole':'training','validPixels':int(ok.sum()),'medianLumaByHeightFromTop':prof})
cv2.imwrite(str(R/'far-guard-training-profile-rectified-private.png'),np.vstack(out))
(R/'far-guard-profile-photo-evidence-private.json').write_text(json.dumps(rows,indent=2))

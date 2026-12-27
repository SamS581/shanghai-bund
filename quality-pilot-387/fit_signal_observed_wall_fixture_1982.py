"""Fit the vertical pole, white equipment head and bright luminous point
from five training photos. Two complete reserve photos remain independent.
Appearance-only scenic reconstruction: not functional CCTV/radio hardware."""
import json,numpy as np
from scipy.optimize import least_squares
from pathlib import Path
from PIL import Image,ImageDraw
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=q['C'],q['frame'],q['K']
# Native source marks: pole base, vertical gray pole top and
# observed luminous point. Shape of equipment is not assumed from function.
marks=json.load(open(O/'wall-fixture-manual-feature-marks-private.json'));train={int(k):v for k,v in marks['train'].items()};hold={int(k):v for k,v in marks['holdout'].items()}
def project(p,i):
 a=(p-C[i])@A.T;return a[:,:2]/a[:,2,None]*K[0,0]+K[:2,2]
def tri(k):
 M=np.zeros((3,3));v=np.zeros(3)
 for i,uvs in train.items():
  u,vv=uvs[k];d=np.array([(u-K[0,2])/K[0,0],(vv-K[1,2])/K[1,1],1.])@A;d/=np.linalg.norm(d);m=np.eye(3)-np.outer(d,d);M+=m;v+=m@C[i]
 return np.linalg.solve(M,v)
raw=np.array([tri(k) for k in range(3)])
def points(x):
 return np.array([[x[0],x[1],x[2]],[x[0]+x[3],x[4],x[2]+x[5]],[x[0]+x[6],x[7],x[2]+x[8]]])
def res(x):
 p=points(x);r=[(project(p,i)-uv).ravel()for i,uv in train.items()]
 return np.r_[np.concatenate(r),x[3]*12,x[5]*12,x[6]*12,x[8]*12]
x=np.r_[raw[0],raw[1,0]-raw[0,0],raw[1,1],raw[1,2]-raw[0,2],raw[2,0]-raw[0,0],raw[2,1],raw[2,2]-raw[0,2]]
f=least_squares(res,x,loss='soft_l1',f_scale=5.);p=points(f.x)
print('raw',raw,'fit',p)
rr={};marks={**train,**hold}
for i,uv in marks.items():
 z=project(p,i);err=np.linalg.norm(z-uv,axis=1);rr[i]={'errorsPx':err.tolist(),'reserve':i in hold}
 print(i, 'actual',uv,'projected',z.round(2),'errors',err.round(2))
 im=Image.open(O/f'local-canopy-source{i}-private.jpg').convert('RGB');d=ImageDraw.Draw(im)
 for m,v in zip(uv,z):
  d.ellipse((m[0]-3,m[1]-3,m[0]+3,m[1]+3),outline='yellow',width=2);d.ellipse((v[0]-4,v[1]-4,v[0]+4,v[1]+4),outline='cyan',width=2)
 a=np.vstack([uv,z]);lo=np.floor(a.min(0)-23).astype(int);hi=np.ceil(a.max(0)+23).astype(int);im=im.crop((*lo,*hi));im.save(O/f'wall-fixture-source{i}-mark-private.jpg')
wall=json.load(open(O/'stairwell-actual-display-wall-geometry-private.json'))
P=np.array(wall['planeOrigin']);U=np.array(wall['horizontalAxis']);N=np.array(wall['frontNormal']);u=(p[0]-P)@U;d=(p[0]-P)@N
y=wall['leftTop']+(wall['rightTop']-wall['leftTop'])*(u-wall['leftU'])/(wall['rightU']-wall['leftU'])
print('base wall u,offset,topDifference',u,d,p[0,1]-y)
(O/'wall-fixture-geometry-private.json').write_text(json.dumps({'worldPoints':p.tolist(),'train':train,'holdout':hold,'baseWallU':float(u),'baseWallDepth':float(d),'baseTopDifference':float(p[0,1]-y),'wallTop':float(y)},indent=2))
(O/'wall-fixture-fit-public.json').write_text(json.dumps({'limits':'Appearance only, manual native source feature marks, low-res distant head features. Not operational equipment. No functional interpretation of boxes.','trainingViews':len(train),'wholePhotoReserves':len(hold),'perView':rr,'baseTopDifferenceM':float(p[0,1]-y),'heightM':float(p[1,1]-p[0,1]),'luminousPointAboveBaseM':float(p[2,1]-p[0,1])},indent=2))

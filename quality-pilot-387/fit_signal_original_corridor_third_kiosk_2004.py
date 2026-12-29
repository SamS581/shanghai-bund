"""Triangulate a mobile blue-roofed white service booth observed in adjacent
training panoramas. Labels are manually measured front body corners, not
held-out images. Use two unused training images to check projected features."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
C={q['row']:q for q in json.load(open(R/'original-corridor-third-west-kiosk-cameras-private.json'))}
# Top body (just beneath dark transom), and white/blue seam corners.
M=json.load(open(R/'original-corridor-third-kiosk-marks-private.json'));obs={int(i):p for i,p in M['obs'].items()}
train=[65,66,67,68];hold=[64,69]
rear={int(i):p for i,p in M['rear'].items()}
def reproj(p,i):
 q=C[i];c=np.asarray(q['cameraLocalM']);a=np.asarray(q['cameraFrame']);ray=a@(p-c);return np.array(q['principal'])+q['focalPx']*ray[:2]/ray[2]
def triangulate(obs,train,hold,K):
 pts=[];audit=[]
 for k in range(K):
  AA=[];bb=[]
  for i in train:
   q=C[i];d=np.r_[(np.array(obs[i][k])-q['principal'])/q['focalPx'],1]@np.array(q['cameraFrame']);d/=np.linalg.norm(d);m=np.eye(3)-np.outer(d,d);AA.append(m);bb.append(m@np.array(q['cameraLocalM']))
  x=np.linalg.lstsq(np.concatenate(AA),np.concatenate(bb),rcond=None)[0];r=least_squares(lambda p:np.concatenate([reproj(p,i)-obs[i][k]for i in train]),x,loss='soft_l1',f_scale=1.5);p=r.x;pts.append(p);tr=[float(np.linalg.norm(reproj(p,i)-obs[i][k]))for i in train];te=[float(np.linalg.norm(reproj(p,i)-obs[i][k]))for i in hold];audit.append(dict(corner=k,trainingMedianPx=float(np.median(tr)),reservedMedianPx=float(np.median(te)),reservedErrorsPx=te))
 return np.asarray(pts),audit
pts,audit=triangulate(obs,train,hold,4)
back,backAudit=triangulate(rear,train,[64],2)
P=np.asarray(pts)[:,[0,2,1]]*[1,-1,1];B=np.asarray(back)[:,[0,2,1]]*[1,-1,1];depth=float(np.linalg.norm(B[0,:2]-P[0,:2]));print('depth',depth,'rear validation',backAudit);w=float(np.linalg.norm(P[0,:2]-P[1,:2]));h=float(np.mean(P[:2,2]-P[2:,2]));print('width',w,'white upper height',h,'audit',audit)
(R/'original-corridor-third-kiosk-fit-private.json').write_text(json.dumps(dict(points=P.tolist(),rearLeft=B.tolist(),depthM=depth,rearAudit=backAudit,observations=obs,training=train,reserved=hold,widthM=w,whiteBodyHeightM=h,audit=audit,limits='Manually matched body corners in known calibrated training views. Hidden depth, chassis, roof profile, and finish inferred. Mobile location only on surveyed date; do not claim a permanent object.'),indent=2))

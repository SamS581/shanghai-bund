"""Triangulate distinctive tall northward glass tower roof corners and
illuminated band from training images. Private marks stored separately.
Camera observations on two further training views reserved for feature
validation, whole-photo appearance comparison is separate."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C={q['row']:q for q in json.load(open(R/'original-corridor-third-north-training-cameras-private.json'))};M=json.load(open(R/'original-corridor-third-tall-tower-marks-private.json'));O={int(i):v for i,v in M['points'].items()};train=M['train'];hold=M['reserved']
def project(p,i):
 q=C[i];a=np.asarray(q['cameraFrame']);r=a@(p-np.asarray(q['cameraLocalM']));return np.array(q['principal'])+q['focalPx']*r[:2]/r[2]
pts=[];report=[]
for j in range(3):
 A=[];b=[]
 for i in train:
  q=C[i];d=np.r_[(np.asarray(O[i][j])-q['principal'])/q['focalPx'],1.]@np.asarray(q['cameraFrame']);d/=np.linalg.norm(d);N=np.eye(3)-np.outer(d,d);A.append(N);b.append(N@np.asarray(q['cameraLocalM']))
 p=np.linalg.lstsq(np.concatenate(A),np.concatenate(b),rcond=None)[0];opt=least_squares(lambda p:np.concatenate([project(p,i)-O[i][j]for i in train]),p,loss='soft_l1',f_scale=1.1);p=opt.x;pts.append(p);a=[float(np.linalg.norm(project(p,i)-O[i][j]))for i in train];c=[float(np.linalg.norm(project(p,i)-O[i][j]))for i in hold];report.append(dict(landmark=j,trainingMedianPx=float(np.median(a)),reservedMedianPx=float(np.median(c)),reservedErrorsPx=c))
P=np.asarray(pts)[:,[0,2,1]]*[1,-1,1];width=np.linalg.norm(P[0,:2]-P[1,:2]);height=P[1,2]-P[2,2];horizontal=np.linalg.norm(P[1,:2]-P[2,:2]);print('roof width',width,'roof to band',height,'vertical axis horizontal mismatch',horizontal,'errors',report)
(R/'original-corridor-third-tall-tower-fit-private.json').write_text(json.dumps(dict(landmarks=P.tolist(),roofWidthM=float(width),roofToBandM=float(height),verticalHorizontalMismatchM=float(horizontal),fit=report,limits='Observed skyline corner and visible band fit; no name or overall height claim without separate base landmarks. A coherent surface requires more registration and texture validation.'),indent=2))

# Use a physically coherent common vertical edge for right roof and band;
# both roof corners share approximate elevation, fit all observations jointly.
# This avoids the large monocular depth uncertainty of independent endpoints.
p0,p1,p2=np.asarray(pts)
x0=np.r_[p0[[0,2]],p1[[0,2]],(p0[1]+p1[1])/2,p2[1]]
def unpack(x):return np.array([[x[0],x[4],x[1]],[x[2],x[4],x[3]],[x[2],x[5],x[3]]])
def residual(x):return np.concatenate([project(p,i)-O[i][k]for k,p in enumerate(unpack(x))for i in train])
fit=least_squares(residual,x0,loss='soft_l1',f_scale=1.2,max_nfev=100);A=unpack(fit.x);Q=A[:,[0,2,1]]*[1,-1,1];t=np.array([np.linalg.norm(project(p,i)-O[i][k])for k,p in enumerate(A)for i in train]);e=np.array([np.linalg.norm(project(p,i)-O[i][k])for k,p in enumerate(A)for i in hold]);print('vertical constrained width',np.linalg.norm(Q[0,:2]-Q[1,:2]),'height roof to band',Q[1,2]-Q[2,2],'held independent median/max',np.median(e),e.max())
f=R/'original-corridor-third-tall-tower-fit-private.json';d=json.load(open(f));d['verticalFit']=dict(landmarks=Q.tolist(),roofWidthM=float(np.linalg.norm(Q[0,:2]-Q[1,:2])),roofToBandM=float(Q[1,2]-Q[2,2]),trainingMedianPx=float(np.median(t)),reservedMedianPx=float(np.median(e)),reservedMaxPx=float(e.max()),limits='Approximate vertical fit; no separate overall base/roof elevation survey. Far-roof angular validation only.');f.write_text(json.dumps(d,indent=2))

# Visible lower edge is not necessarily physical ground; use only this
# independently observed image boundary for visible texture support.
b={int(i):v for i,v in M['visible_base_right'].items()}
xy=A[1,[0,2]];z0=np.array([max(-10,A[1,1]*.08)])
rf=least_squares(lambda z:np.concatenate([project(np.array([xy[0],z[0],xy[1]]),i)-b[i]for i in train]),z0,loss='soft_l1',f_scale=1.4)
e=[float(np.linalg.norm(project(np.array([xy[0],rf.x[0],xy[1]]),i)-b[i]))for i in train];d['visibleLowerFacade']=dict(heightM=float(rf.x[0]),trainingMedianPx=float(np.median(e)),limits='Visible lower front above nearer buildings; no base/basement claim.');f.write_text(json.dumps(d,indent=2));print('visible lower facade height',rf.x[0], 'median residual',np.median(e))

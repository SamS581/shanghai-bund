"""Visually select actual lamp shade matches, refine one missed shade using
manual training-only observations, infer stone pier cap center using
neighboring measured mast height. No base independently measured here."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-fourth-pier-shade-candidates-private.json'));G=json.load(open(R/'original-corridor-fourth-deck-private.json'));C={q['row']:q for q in json.load(open(R/'original-corridor-fourth-rail-reference-cameras-private.json'))};B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);rail=np.array(G['rail']);ss=np.linspace(G['stationStart'],G['stationEnd'],len(rail));tree=cKDTree(rail[:,:2])
# Source review selection supplied privately after examining actual crops.
I=json.load(open(R/'original-corridor-fourth-pier-selected-indices-private.json'));marks=json.load(open(R/'original-corridor-fourth-manual-gap-shade-marks-private.json'))
def fit(m):
 A=[];bb=[]
 for i,x,y in m:
  q=C[i];assert q['part']=='train';o=np.asarray(q['cameraLocalM']);d=np.asarray(q['cameraFrame']).T@np.r_[(np.array([x,y])-q['principal'])/q['focalPx'],1.];d/=np.linalg.norm(d);N=np.eye(3)-np.outer(d,d);A.append(N);bb.append(N@o)
 a=np.linalg.lstsq(np.concatenate(A),np.concatenate(bb),rcond=None)[0]
 def fun(p):
  z=[]
  for i,x,y in m:
   q=C[i];v=np.asarray(q['cameraFrame'])@(p-np.asarray(q['cameraLocalM']));z.extend(np.asarray(q['principal'])+q['focalPx']*v[:2]/v[2]-[x,y])
  return z
 p=least_squares(fun,a,loss='soft_l1',f_scale=2.).x;return p,np.linalg.norm(np.asarray(fun(p)).reshape(-1,2),axis=1)
p,err=fit(marks);loo=[]
for j,(i,x,y) in enumerate(marks):
 p0,_=fit(marks[:j]+marks[j+1:]);q=C[i];v=np.asarray(q['cameraFrame'])@(p0-np.asarray(q['cameraLocalM']));loo.append(float(np.linalg.norm(np.array(q['principal'])+q['focalPx']*v[:2]/v[2]-[x,y])))
off,k=tree.query((B@p)[:2]);h=(B@p)[2]-rail[k,2]
manual=dict(world=(B@p).tolist(),station=float(ss[k]),railOffsetM=float(off),heightAboveRailGround=float(h),medianPx=float(np.median(err)),maxPx=float(err.max()),rows=[z[0]for z in marks],trainingPx=[z[1:]for z in marks],leaveOneMedianPx=float(np.median(loo)),leaveOneMaxPx=float(max(loo)))
print('manual gap shade',manual)
out=[dict(shade=D[i]['shade'],sourceCandidateIndex=i)for i in I]
if manual['medianPx']<5 and manual['leaveOneMedianPx']<5 and manual['railOffsetM']<3.2 and 3.65<h<4.55:out.append(dict(shade=manual,sourceCandidateIndex='manual gap'))
first=json.load(open(R/'original-corridor-fourth-manual-first-shade-marks-private.json'))
p,err=fit(first);loo=[]
for j,(i,x,y) in enumerate(first):
 p0,_=fit(first[:j]+first[j+1:]);q=C[i];v=np.asarray(q['cameraFrame'])@(p0-np.asarray(q['cameraLocalM']));loo.append(float(np.linalg.norm(np.array(q['principal'])+q['focalPx']*v[:2]/v[2]-[x,y])))
off,k=tree.query((B@p)[:2]);h=(B@p)[2]-rail[k,2]
manualFirst=dict(world=(B@p).tolist(),station=float(ss[k]),railOffsetM=float(off),heightAboveRailGround=float(h),medianPx=float(np.median(err)),maxPx=float(err.max()),rows=[z[0]for z in first],trainingPx=[z[1:]for z in first],leaveOneMedianPx=float(np.median(loo)),leaveOneMaxPx=float(max(loo)))
print('manual seam shade',manualFirst)
if manualFirst['medianPx']<5 and manualFirst['leaveOneMedianPx']<6 and manualFirst['railOffsetM']<3.2 and 3.65<h<4.55 and ss[0]+.4<manualFirst['station']<ss[-1]-.3:out.append(dict(shade=manualFirst,sourceCandidateIndex='manual seam'))
out=sorted(out,key=lambda a:a['shade']['station']);previous=json.load(open(R/'original-corridor-third-pier-selected-private.json'));mast=float(np.median([q['mastHeightM'] for q in previous if not q['base'].get('inferred',False)]));assert 2.6<mast<3.2 and len(out)>=5
for j,q in enumerate(out):
 b=q['shade'];a=np.asarray(b['world'])-np.array([0,0,mast]);k=int(np.argmin(abs(ss-b['station'])));q['name']=chr(65+j);q['base']=dict(world=a.tolist(),station=b['station'],railOffsetM=b['railOffsetM'],heightAboveRailGround=float(a[2]-rail[k,2]),medianPx=0.,maxPx=0.,rows=[],inferred=True);q['baseMethod']='inferred vertical axis and median adjacent measured mast height';q['mastHeightM']=mast;q['mastXYDifferenceM']=0.
(R/'original-corridor-fourth-pier-selected-private.json').write_text(json.dumps(out,indent=2));print('visually selected measured shades',len(out),'all bases inferred',mast,[(q['name'],round(q['shade']['station'],1),round(q['shade']['medianPx'],2))for q in out])

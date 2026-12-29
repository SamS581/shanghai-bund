"""Fit manually reviewed training-only shade correspondences, with leave-one-camera-out
cross-checks. Infer each cap by a neighboring measured mast height; no survey claim."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
D5=json.load(open(R/'original-corridor-fifth-refined-deck-private.json'));D6=json.load(open(R/'original-corridor-sixth-refined-deck-private.json'));rail=np.concatenate([np.array(D5['rail']),np.array(D6['rail'])[1:]])
ss=np.r_[np.linspace(D5['stationStart'],D5['stationEnd'],len(D5['rail'])),np.linspace(D6['stationStart'],D6['stationEnd'],len(D6['rail']))[1:]]
tree=cKDTree(rail[:,:2]);C={q['row']:q for q in json.load(open(R/'original-corridor-remaining-rail-reference-cameras-private.json'))};B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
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
marks=json.load(open(R/'original-corridor-remaining-manual-shade-marks-private.json'));D=json.load(open(R/'original-corridor-remaining-pier-shade-candidates-private.json'));out=[]
for ix,m in enumerate(marks):
 p,err=fit(m);off,k=tree.query((B@p)[:2]);h=(B@p)[2]-rail[k,2]
 loo=[]
 if len(m)>=3:
  for j,(i,x,y) in enumerate(m):
   p0,_=fit(m[:j]+m[j+1:]);q=C[i];v=np.asarray(q['cameraFrame'])@(p0-np.asarray(q['cameraLocalM']));loo.append(float(np.linalg.norm(np.array(q['principal'])+q['focalPx']*v[:2]/v[2]-[x,y])))
 # Prefer cross-validated automatic candidate matching manually identified actual shade,
 # with independent support in at least three source images.
 candidates=[]
 for j,c in enumerate(D):
  z=c['shade'];w=np.asarray(z['world']);errors=[]
  for i,x,y in m:
   q=C[i];v=np.asarray(q['cameraFrame'])@(B.T@w-np.asarray(q['cameraLocalM']))
   if v[2]<=0:errors.append(1e6);continue
   errors.append(float(np.linalg.norm(np.asarray(q['principal'])+q['focalPx']*v[:2]/v[2]-[x,y])))
  if max(errors)<10 and np.median(errors)<6 and z['railOffsetM']<3.0:candidates.append((float(np.median(errors)),j,z))
 print(ix,'manual',round(float(ss[k]),1),round(float(off),2),round(float(h),2),round(float(np.median(err)),2),[round(x,2)for x in loo], 'automatic',[(round(a,2),j)for a,j,z in candidates])
 if candidates:
  _,j,z=min(candidates);out.append(dict(shade=z,sourceCandidateIndex=j))
 elif len(m)>=3 and np.median(err)<5 and max(err)<9 and np.median(loo)<7 and max(loo)<14 and off<3.0 and 3.60<h<4.65:
  out.append(dict(shade=dict(world=(B@p).tolist(),station=float(ss[k]),railOffsetM=float(off),heightAboveRailGround=float(h),medianPx=float(np.median(err)),maxPx=float(err.max()),rows=[z[0]for z in m],trainingPx=[z[1:]for z in m],leaveOneMedianPx=float(np.median(loo)),leaveOneMaxPx=float(max(loo))),sourceCandidateIndex='manual '+str(ix)))
# Additional candidates explicitly inspected over multiple actual training crops.
for j in json.load(open(R/'original-corridor-remaining-visual-candidate-indices-private.json')):
 z=D[j]['shade']; assert len(z['rows'])>=3 and z['leaveOneMedianPx']<5.;out.append(dict(shade=z,sourceCandidateIndex=j))
previous=json.load(open(R/'original-corridor-third-pier-selected-private.json'));mast=float(np.median([q['mastHeightM'] for q in previous if not q['base'].get('inferred',False)]))
out=sorted(out,key=lambda a:a['shade']['station']);unique=[]
for q in out:
 if unique and q['shade']['station']-unique[-1]['shade']['station']<3:continue
 unique.append(q)
for j,q in enumerate(unique):
 b=q['shade'];a=np.asarray(b['world'])-np.array([0,0,mast]);k=int(np.argmin(abs(ss-b['station'])));q['name']=chr(65+j);q['base']=dict(world=a.tolist(),station=b['station'],railOffsetM=b['railOffsetM'],heightAboveRailGround=float(a[2]-rail[k,2]),medianPx=0.,maxPx=0.,rows=[],inferred=True);q['baseMethod']='inferred vertical axis and median adjacent measured mast height';q['mastHeightM']=mast;q['mastXYDifferenceM']=0.
(R/'original-corridor-remaining-pier-selected-private.json').write_text(json.dumps(unique,indent=2));print('reviewed accepted shades',len(unique),[(q['name'],round(q['shade']['station'],1),round(q['shade']['medianPx'],2))for q in unique])

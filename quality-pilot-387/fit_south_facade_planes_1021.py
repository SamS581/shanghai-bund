"""Training-only robust vertical plane fits from corroborated native stereo.
Freeze map identity gate, require per-anchor support and leave-one-anchor-out
stability. This proposes geometry offsets, does not move meshes."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path(__file__).resolve().parent;src=p/'south-finance-981';d=p/'south-city-native-1014';G=json.load(open(src/'context-ray-1000-private.json'))['geometry'];audit=json.load(open(d/'plane-audit-1017-public.json'));cap=json.load(open(src/'hotel-cap-1011-public.json'))
P=[];A=[]
for j,f in enumerate(sorted(d.glob('*-depth-private.npz'))):
 a=np.load(f);C=a['C'];R=a['R'];F=float(a['F']);D=a['depth'];H,W=D.shape;y,x=np.where(a['crossSupported']);ray=np.stack(((x+.5-W/2)/F,(y+.5-H/2)/F,np.ones_like(x)),axis=-1)@R;P.append(C+ray*D[y,x,None]);A.append(np.full(len(x),j))
P=np.concatenate(P);A=np.concatenate(A);rng=np.random.default_rng(1021)
rows=[]
def plane(v,N,theta,off):
 c,s=np.cos(theta),np.sin(theta);nx=c*N[0]+s*N[2];nz=-s*N[0]+c*N[2];return v[:,0]*nx+v[:,2]*nz-off
for row in audit['rows']:
 if row['within6m']<50 or len(row['perAnchor'])<2:continue
 g=next(g for g in G if g['name']==row['object']);V=np.array(g['V'])
 if g['name']==cap['object']:V[np.isclose(V[:,1],cap['oldTopM']),1]=cap['capM']
 pts=V[g['F'][row['faceIndex']]];N=np.array(row['planeNormalM']);T=np.cross([0,1,0],N);T/=np.linalg.norm(T);U=pts@T;offset=float(np.mean(pts@N));u=P@T
 ok=(u>U.min()+1)&(u<U.max()-1)&(P[:,1]>max(18,pts[:,1].min()+2))&(P[:,1]<pts[:,1].max()-2)&(abs(P@N-offset)<8)
 X=P[ok];J=A[ok]
 if len(X)<100:continue
 # Centered parameterization prevents angle-offset correlation.
 C0=np.mean(pts,axis=0);X=X-C0
 def fit(mask):
  x=X[mask];a=J[mask];best=None
  for theta in np.deg2rad(np.arange(-15.,15.1,1.5)):
   c,s=np.cos(theta),np.sin(theta);n=np.array([c*N[0]+s*N[2],0,-s*N[0]+c*N[2]])
   dots=x@n
   for off in np.arange(-6.,6.1,.4):
    inside=abs(dots-off)<1.8
    cnt=np.array([((a==k)&inside).sum() for k in np.unique(a)])
    if len(cnt)<2 or (cnt>=10).sum()<2:continue
    score=np.minimum(cnt,60).sum()
    if best is None or score>best[0]:best=score,theta,off
  if best is None:return None
  # Robust local refine on consensus, not all mixed neighboring shell points.
  h=np.array(best[1:]);ins=abs(plane(x,N,*h))<2.2
  if ins.sum()<20:return None
  sol=least_squares(lambda z:plane(x[ins],N,*z),h,bounds=([-np.deg2rad(17),-7],[np.deg2rad(17),7]),loss='soft_l1',f_scale=.9)
  return sol.x
 model=fit(np.ones(len(X),bool))
 if model is None:continue
 delta=plane(X,N,*model);base=plane(X,N,0,0.);ins=abs(delta)<2.;counts=[int(((J==k)&ins).sum()) for k in np.unique(J)]
 loo=[]
 for k in np.unique(J):
  mod=fit(J!=k)
  if mod is None:continue
  test=J==k;loo.append({'anchorIndex':int(k),'leftOutMedianOldM':float(np.median(abs(base[test]))),'leftOutMedianNewM':float(np.median(abs(plane(X[test],N,*mod)))),'angleDeg':float(np.rad2deg(mod[0])),'localOffsetM':float(mod[1]),'heldOutPoints':int(test.sum())})
 consistent=len(loo)>=3 and (np.max([z['angleDeg'] for z in loo])-np.min([z['angleDeg'] for z in loo])<5.) and (np.max([z['localOffsetM'] for z in loo])-np.min([z['localOffsetM'] for z in loo])<2.0) and sum(z['leftOutMedianNewM']<z['leftOutMedianOldM'] for z in loo)>=3 and sum(x>=20 for x in counts)>=3
 rows.append({'object':g['name'],'faceIndex':row['faceIndex'],'trainingPointsWithinMapGate':len(X),'inliersWithin2m':int(ins.sum()),'perAnchorInliers':counts,'angleDeg':float(np.rad2deg(model[0])),'offsetAtCenterM':float(model[1]),'centerM':C0.tolist(),'oldMedianAbsM':float(np.median(abs(base))),'newMedianAbsM':float(np.median(abs(delta))),'leaveOneAnchorOut':loo,'qualified':bool(consistent)})
 print(rows[-1],flush=True)
(d/'plane-fit-1021-public.json').write_text(json.dumps({'testedPlanes':len(rows),'qualifiedPlanes':sum(r['qualified'] for r in rows),'rows':rows,'limits':'Constrained vertical consensus from training stereo, three-anchor leave-one-out stability. Even qualifying offsets require real source facade identity and actual beauty validation.'},indent=2))

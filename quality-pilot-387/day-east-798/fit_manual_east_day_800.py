"""Manually matched distant architectural landmarks, independent Pearl-axis
horizontal registration, permits a shifted principal point (cropped or
perspective-corrected photograph). Five frozen dusk training cameras.
No heldout photo colors. Source calibration must pass reserved landmarks."""
from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
P=Path(__file__).parent
D={str(q['stationTarget']):q for q in json.load(open(P/'manual-grid-private.json'))['training']}
K=list(D);f=1400/(2*np.tan(np.radians(95/2)));cy=700*.77
# Exact point picks in 1400x700 display crops, source new at 1800x1012.
# Different viewing-angle roof centers explicitly treated as approximate.
# Use axis of independently triangulated Pearl to correct per-camera shared
# horizontal drift. Other landmark offsets are not individually shifted.
tracks=[
 ('Pearl small sphere center', [582.5,228.5],[[644,286],[578,289],[512.5,285.5],[443.5,281.8],[378.1,278.0]],'fit'),
 ('Pearl upper sphere center',[582.5,348.6],[[644.2,337.6],[578.5,340],[512.4,337.3],[443.5,336.3],[378.0,332.9]],'fit'),
 ('Pearl lower sphere center',[582.4,664.7],[[644.0,472],[578,472],[512.6,472],[443.5,471],[378.0,471]],'reserve'),
 ('Shanghai Tower roof center',[1213.8,242.4],[[980,254.5],[937.7,255.5],[898.8,254.3],[863.5,252.5],[832.2,246.6]],'fit'),
 ('SWFC roof outer left',[1022.4,406.3],[[885.5,344.8],[851.3,344.8],[816.1,345.7],[784.8,345.7],[757.8,341.1]],'fit'),
 ('SWFC roof outer right',[1085.9,401.8],[[915.4,340.2],[879.8,341],[844.7,340.0],[812.3,341.0],[781.1,335.7]],'reserve'),
 ('IFC dark tower roof corner',[934.1,489.0],[[820.6,388.6],[767.9,390.9],[719.3,386.7],[667.2,388.9],[619.9,385.2]],'fit'),
 ('Narrow tower crown center',[751.0,551.1],[[744.6,419.6],[697.5,420.8],[650.6,419.5],[605.8,420.7],[560.7,416.5]],'fit'),
 ('SWFC aperture upper left',[1033.1,423.0],[[892.1,354.8],[854.8,354.1],[821.7,354.4],[791.5,352.4],[762.8,352.1]],'fit'),
 ('SWFC aperture upper right',[1075.4,421.6],[[912.1,351.9],[875.7,351.1],[839.4,350.7],[807.9,349.9],[778.7,349.3]],'reserve'),
 ('SWFC aperture lower right',[1070.2,446.0],[[908.9,365.2],[872.7,363.1],[837.0,363.0],[805.6,362.2],[776.0,362.4]],'reserve'),
 ('Gold tower crown center',[1485.1,579.0],[[1100.2,404],[1030.4,405.3],[971.7,402.5],[904.5,403],[851.5,400.1]],'reserve')
]
C=np.array([D[k]['C'] for k in K]);axis=np.array([883.4889083593732,-251.6992518569958])
expected=700+f*(axis[1]-C[:,2])/(axis[0]-C[:,0])-.5
obs=np.mean(np.array([t[2] for t in tracks[:3]])[:,:,0],axis=0)
offset=expected-obs
X=[];U=[];rows=[]
for name,u,v,kind in tracks:
 v=np.array(v);v[:,0]+=offset
 ray=np.c_[np.ones(len(v)),(cy-v[:,1]-.5)/f,(v[:,0]+.5-700)/f];ray/=np.linalg.norm(ray,axis=1)[:,None]
 M=np.eye(3)-ray[:,:,None]*ray[:,None,:]
 x=np.linalg.solve(M.sum(0),np.einsum('ijk,ik->j',M,C))
 if name.startswith('Pearl'):
  # constrained common physical axis; y independently fitted from elevation.
  x[0],x[2]=axis; x[1]=np.mean(C[:,1]+(cy-v[:,1]-.5)/f*(x[0]-C[:,0]))
 a=x-C;pred=np.c_[a[:,2]/a[:,0]*f+700-.5,cy-a[:,1]/a[:,0]*f-.5];e=np.linalg.norm(pred-v,axis=1)
 rows.append({'name':name,'kind':kind,'world':x.tolist(),'trainResiduals':e.tolist(),'sourcePixel':u})
 X.append(x);U.append(u)
X=np.array(X);U=np.array(U);fit=np.array([t[3]=='fit' for t in tracks])
def R(p):
 yaw,pitch,roll=np.radians(p[:3]);fw=np.array([np.cos(yaw)*np.cos(pitch),np.sin(pitch),np.sin(yaw)*np.cos(pitch)]);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);return np.stack([rr*np.cos(roll)+dd*np.sin(roll),-rr*np.sin(roll)+dd*np.cos(roll),fw])
def project(p):
 a=(X-p[3:6])@R(p).T
 return a[:,:2]/a[:,2,None]*p[6]+[900,p[7]]
# Approximate GPS prior obtained from observed Pearl and Customs House positions,
# not survey-grade georeferencing. Constrain view to plausible nearby north Bund.
# Source GPS from Wikimedia. Test a shifted vertical principal point.
def func(p,reg):
 e=(project(p)[fit]-U[fit]).ravel()
 return np.r_[e,(p[3]-68)/reg,(p[5]+301)/reg,(p[4]-0.2)/4,p[1]/1,p[2]/.3]
sols=[]
for initial in [1400.,1550.]:
 for reg in [35.]:
  p=least_squares(lambda p:func(p,reg),[15,0,0,68,.2,-301,initial,830],bounds=([-45,-1,-.5,-20,-4,-420,1100,400],[45,1,.5,160,7,-200,2600,1000]),loss='soft_l1',f_scale=2,max_nfev=1000).x
  pred=project(p);errs=np.linalg.norm(pred-U,axis=1);sols.append((p,errs,pred))
for p,e,pr in sols:
 print('pose',p.round(2),'fit',np.median(e[fit]),'reserve',np.median(e[~fit]),'errors',e.round(2))
best=min(sols,key=lambda a:np.median(a[1][fit]))
p,e,pr=best
for q,j in zip(rows,range(len(rows))):q.update(sourcePrediction=pr[j].tolist(),sourceResidual=float(e[j]))
out={'C':p[3:6].tolist(),'R':R(p).tolist(),'K':[[float(p[6]),0,900],[0,float(p[6]),float(p[7])],[0,0,1]],'size':[1800,1012],'poseParameters':p.tolist(),'trainingHorizontalOffsets':dict(zip(K,offset.tolist())),'features':rows,'fitMedianPx':float(np.median(e[fit])),'reservedMedianPx':float(np.median(e[~fit])),'limits':'Hand-measured distant features. Approximate GPS prior via independent landmark locations, not exact georeferencing. Free vertical crop principal point. Pearl-axis shared horizontal correction; three reserved features for diagnostic; not automatically selected.'}
(P/'manual-calibration-800-private.json').write_text(json.dumps(out,indent=2))
print(out['trainingHorizontalOffsets'])

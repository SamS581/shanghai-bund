"""Test bank-constrained lamp axis; report failed placement. Original mesh unchanged."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
D=Path(__file__).resolve().parent;J=D.parent
a=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=a['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));f=np.array(cfg['targetXYZ'])-cfg['actualWalkingHeightCameraXYZ'];f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
def project(P,i):
 d=P-C[i];return np.array([449.5+600*d@r/(d@f),299.5-600*d@u/(d@f)])
l=json.load(open(D/'east-visible-lamp-public.json'));g=json.load(open(J/'signal-east-bank-railing-candidate/signal-east-bank-rail-public.json'));rp=np.array(g['railAnchorXZ']);n=np.array(g['inwardNormalXZ']);d=np.array(g['tangentXZ']);B=rp-.15*n
obs={int(i):v for i,v in {**l['trainingObservationsPixels'],**l['reserveObservationsPixels']}.items()}
tr=[63,65,66];res=[64]
def points(z):
 st,off,*ys=z;P=B+d*st+n*off;return np.array([[P[0],y,P[1]]for y in ys])
def fun(z,ids=tr):return np.concatenate([project(p,i)-o for i in ids for p,o in zip(points(z),obs[i])])
yf=g['curbFootY'];cases=[]
for scope,lo,hi,init,loss in [
 ('edge-to-half-meter-inland equal-weight',[-3,0,-1,-2,yf+.25],[3,.5,3,2,yf+1.6],[0,.15,1.24,.5,-1.88],'linear'),
 ('edge-to-half-meter-inland robust sensitivity',[-3,0,-1,-2,yf+.25],[3,.5,3,2,yf+1.6],[0,.15,1.24,.5,-1.88],'soft_l1'),
 ('minimum fifteen-cm inland equal-weight',[-3,.15,-1,-2,yf+.25],[3,.5,3,2,yf+1.6],[0,.2,1.2,.6,-1.8],'linear'),
 ('within selected 7.77m deck span',[-8.67,.15,-1,-2,yf+.25],[-.9,.5,3,2,yf+1.6],[-1.2,.2,1.2,.6,-1.8],'linear')]:
 sol=least_squares(fun,init,bounds=(lo,hi),loss=loss,f_scale=2.);z=sol.x;P=points(z);err={str(i):np.linalg.norm(fun(z,[i]).reshape(-1,2),axis=1).tolist()for i in tr+res}
 cases.append(dict(scope=scope,loss=loss,stationM=float(z[0]),inlandM=float(z[1]),axisWorldXYZ=P.tolist(),totalLampHeightM=float(z[2]-z[-1]),pierNominalHeightAboveCurbM=float(z[-1]-yf),trainingMedianPx=float(np.median([e for i in tr for e in err[str(i)]])),trainingWorstPx=float(max(e for i in tr for e in err[str(i)])),reserveMedianPx=float(np.median(err['64'])),perCameraPointResidualsPx=err,axisOutsideExistingSelectedDeckSpanM=float(max(z[0]+.9,-8.67-z[0],0.))))
out=dict(status='REJECTED constrained bank placement; no accepted transform, original lamp NPZ unchanged',
 sourceSameFeatureTrain=tr,sourceSameFeatureReserve=res,originalImageOnly={'trainingMedianPx':l['trainingMedianErrorPx'],'reserveMedianPx':l['reserveMedianErrorPx'],'axis':l['pointsWorldXYZ']},
 criteria='≤20px reasonable median training, no rejected camera artificially hidden by robust loss; grounded scope only. Pier height constrained .25–1.6m above candidate map-constrained curb.',
 cases=cases,reason='Equal-weight edge optimum marginally exceeds 20px with source63 ~38–41px errors. Robust fit reduces median only by rejecting source63 (54–58px). Physically inside-bank and existing deck cases are worse. All good-looking unconstrained plan candidates lie beyond selected rail/deck endpoint, so a new lamp is not supported by selected short deck. No transform promoted.')
(D/'east-lamp-bank-constraint-rejection-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

"""Physical tower height constraint on previous 2026 ring landmark picks.
Fit shared global axis and common source-camera elevation bias using six
geometry-train cameras; keep two reserve geometry cameras independent.
Published height 468m: fixed vertical scale instead of overfitting tip."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
P=Path('quality-pilot-387/journey-expansion-1493/pearl-ring-tower-calibration-1529')
c=json.load(open(P/'crops-1529-private.json'));pick=json.load(open(P/'tower-landmark-picks-1529-private.json'));xy=np.array(pick['picks'],float);roles=np.array(pick['trainRoles']);C=np.array([q['C']for q in c]);R=np.array([q['R']for q in c]);W=c[0]['sourceW'];H=c[0]['sourceH'];xy[:,:,0]=(xy[:,:,0]+np.array([q['x0']for q in c])[:,None])%W
grade=-3.43;top=grade+468
def points(x):
 return np.array([[x[0],top,x[1]],[x[0],x[2],x[1]],[x[0],x[3],x[1]]])
def residual(x):
 v=points(x)[None]-C[:,None];q=np.einsum('nki,nij->nkj',v,R);dep=np.linalg.norm(q,axis=-1)
 xx=np.mod(np.arctan2(q[...,0],-q[...,2]),2*np.pi)*W/(2*np.pi)-.5
 yy=(.5-np.arcsin(np.clip(q[...,1]/dep,-1,1))/np.pi)*H-.5+x[4]
 e=np.stack([xx,yy],-1)-xy;e[...,0]=(e[...,0]+W/2)%W-W/2;return e
bounds=([850,-270,263,84,-15],[900,-225,293,105,15])
fit=least_squares(lambda x:residual(x)[roles].ravel(),[870.65,-251.14,276.,96.,0],bounds=bounds,loss='soft_l1',f_scale=2.0)
def met(x,sel):
 e=np.linalg.norm(residual(x)[sel],axis=-1);return {'medianPx':float(np.median(e)),'maxPx':float(e.max()),'n':int(e.size)}
rep={'publishedTowerHeightM':468,'assumedBaseGradeY':grade,'sourceHeightReference':'https://www.orientalpearltower.com/','fixedTopY':top,'candidateAxisXZ':fit.x[:2].tolist(),'candidateUpperSphereCenterY':float(fit.x[2]),'candidateLowerSphereCenterY':float(fit.x[3]),'commonImageVerticalBiasPx':float(fit.x[4]),'commonElevationBiasDeg':float(-fit.x[4]*180/H),'train':met(fit.x,roles),'reserve':met(fit.x,~roles),'physicalLandmarksXYZ':points(fit.x).tolist(),'limits':'Published overall height, assumed shared grade, manual center picks, common vertical image bias not actual geodetic survey. Does not replace camera attitudes automatically; independent fit only.'}
(P/'fixed-height-axis-1534-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)

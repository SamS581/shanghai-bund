"""Constrain the C-D source rail line to plausible top heights and source
pier attachment envelope; independent source lines validate direction.
The unconstrained image-only solution is physically implausible vertically.
Actual deck, exact end plinth contact and connected route need audit."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cal={int(x['row']):x for x in json.loads((R/'cd-straight-guard-source-camera-private.json').read_text())};m=json.loads((R/'cd-straight-guard-line-marks-private.json').read_text());F=1.25
def proj(P,i):
 q=cal[i];v=np.array(q['cameraFrame'])@(P-C[i]);return np.array(q['principal'])+q['focalPx']*v[:2]/v[2]
def points(x,z=np.array([505.,517.])):return np.stack([x[0]+x[1]*(z-510.8),x[2]+x[3]*(z-510.8),z],-1)
def res(x,part):
 P=points(x);e=[]
 for i,s in m[part].items():
  l=np.cross(np.r_[proj(P[0],int(i)),1],np.r_[proj(P[1],int(i)),1]);l/=np.linalg.norm(l[:2]);e.extend([l@np.r_[np.array(p)*F,1]for p in s])
 return np.array(e)
# Receiver constraint comes from evaluated C stone-pier bounds after proposed
# translation and existing D pier bounds; line endpoints at approximate inner
# attachment stations, not invented exact measured dimensions.
def residual(x):
 a,b=points(x,np.array([507.55,513.95]));attach=np.array([max(0.,201.76-a[0]),max(0.,a[0]-203.05),max(0.,206.61-b[0]),max(0.,b[0]-208.00)])
 return np.r_[res(x,'training'),attach*24]
f=least_squares(residual,[204.8,.65,-1.78,-.01],bounds=([204.1,.4,-1.95,-.06],[205.5,.85,-1.5,.06]),loss='soft_l1',f_scale=3.)
x=f.x;a,b=points(x,np.array([507.55,513.95]));e={k:abs(res(x,k)).tolist() for k in ('training','reserve')};print(x,a,b,e)
d={'parameters':x.tolist(),'approxAttachmentPoints':[a.tolist(),b.tolist()],'perpendicularNativePx':e};(R/'cd-straight-guard-supported-line-fit-private.json').write_text(json.dumps(d,indent=2))
pub={'trainingViews':3,'reserveViews':2,'trainingMedianNativePx':float(np.median(e['training'])),'reserveMedianNativePx':float(np.median(e['reserve'])),'reserveMaxNativePx':float(np.max(e['reserve'])),'approximateAttachmentLengthM':float(np.linalg.norm(b-a)),'limits':'Constrained source line bounded by existing/proposed source pier footprint and physically plausible rail top heights. Not selected; actual deck support, end connection and old competing guard require verification.'};print(pub);(R/'cd-straight-guard-supported-line-fit-public.json').write_text(json.dumps(pub,indent=2))

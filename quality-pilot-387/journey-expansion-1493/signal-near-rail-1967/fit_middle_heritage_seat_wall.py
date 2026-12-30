"""Joint multi-view front wall cap and base line fit, using static training traces only."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
V=np.array(json.load((R/'original-corridor-third-refined-deck-private.json').open())['vertices']).reshape(-1,31,3);p=V[160,15];east=V[160,0]-p;east[2]=0;east/=np.linalg.norm(east);t=V[164,15]-V[156,15];t[2]=0;t/=np.linalg.norm(t)
M=json.load((P/'nearfield-seat-wall-train-marks-private.json').open());assert M['role']=='train'
cams={q['row']:q for q in json.load((P/'nearfield-heritage-train-cameras-private.json').open())};assert all(c['role']=='train' for c in cams.values())
def geom(x):
 # Signed base grade, slight angle relative to route. Distances transverse from deck center, not arbitrary fixture position.
 d,angle,z,h,s=x;direction=t*np.cos(angle)+east*np.sin(angle);direction/=np.linalg.norm(direction)
 q=p-east*d;q[2]+=z;u=direction.copy();u[2]=s
 return q,u,h
def project(c,w):
 O=B@np.array(c['cameraLocalM']);v=(w-O)@np.array(c['nativeFrame']).T
 return np.array(c['principal'])+c['focal']*v[:,:2]/v[:,2:]
def residual(x,detail=False):
 q,u,h=geom(x);res=[]
 for k,v in M['rows'].items():
  c=cams[int(k)]
  for name,pts in v.items():
   q0=q.copy();q0[2]+=h if name=='top' else 0
   a,b=project(c,np.array([q0-u*35,q0+u*35]));line=(b-a);line/=np.linalg.norm(line);normal=np.array([-line[1],line[0]])
   for r in pts:res.append(float((np.array(r)-a)@normal))
 return np.array(res)
sol=least_squares(residual,[8,0,0,.45,0],bounds=([4,-.25,-.6,.15,-.06],[15,.25,.6,1,.06]),loss='soft_l1',f_scale=3,max_nfev=100)
q,u,h=geom(sol.x);e=abs(residual(sol.x));print('fit',sol.x,'median',np.median(e),'P90',np.percentile(e,90),'max',max(e))
# Determine observed wall span from physical ray-plane intersections (not invented length).
lengths=[];byrow=[]
for k,v in M['rows'].items():
 c=cams[int(k)];O=B@np.array(c['cameraLocalM']);A=np.array(c['nativeFrame']);normal=np.cross(u,[0,0,1]);normal/=np.linalg.norm(normal)
 arr=[]
 for pts in v.values():
  for a,b in pts:
   ray=np.array([(a-c['principal'][0])/c['focal'],(b-c['principal'][1])/c['focal'],1.])@A;lam=((q-O)@normal)/(ray@normal);world=O+lam*ray
   s=(world[:2]-q[:2])@u[:2];lengths.append(s);arr.append(s)
 byrow.append({'row':k,'range':[min(arr),max(arr)]})
# Require direct multi-view corroboration of wall span independent of single endpoints.
s0,s1=np.percentile(lengths,[5,95]);coverage=np.arange(np.ceil(s0),np.floor(s1)+1);sup=[sum(r['range'][0]<=i<=r['range'][1]for r in byrow)for i in coverage];ok=coverage[np.array(sup)>=3]
if len(ok)<2:raise ValueError('no 3-view span')
lo,hi=float(min(ok)),float(max(ok));assert all(x in set(ok.tolist())for x in np.arange(lo,hi+1))
report=dict(parameters=sol.x.tolist(),lineOrigin=q.tolist(),lineDirection=u.tolist(),height=float(h),supportRange=[lo,hi],supportedLengthM=hi-lo,trainMedian=float(np.median(e)),trainP90=float(np.percentile(e,90)),trainMax=float(max(e)),trainingTraceCount=len(e),allTrainingRanges=byrow,heldGates={'medianMaxPx':4,'p90MaxPx':8,'perViewMedianMaxPx':7,'minimumSupportViews':2},limits='Line fit of exposed actual front cap and base only; height/offset/grade fit to training. Span directly covered by >=3 training observations. No wall depth, material, or heldout tuning.')
(P/'nearfield-seat-wall-frozen-fit-private.json').write_text(json.dumps(report,indent=2));print('span',lo,hi, 'length',hi-lo)

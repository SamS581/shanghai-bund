"""Training-only inferred curb line from calibrated image-plane lines.
Test 3D line triangulation, plus fixed-height fit robust to short lateral
baseline. No reserved source used for fit."""
import numpy as np,json
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];m=json.load(open(O/'lower-plaza-curb-training-marks-private.json'));x,y,X,Y=m['cropOriginalPixels'];pw,ph=m['previewSize'];rows=[int(i)for i in m['lines']];planes=[];obs=[]
for i in rows:
 uv=np.array(m['lines'][str(i)],float)*[(X-x)/pw,(Y-y)/ph]+[x,y];p=np.c_[uv,np.ones(len(uv))]
 # Image line with unit xy coefficients.
 a=p[:,:2].mean(0);_,_,V=np.linalg.svd(p[:,:2]-a);normal=V[-1];l=np.r_[normal,-normal@a];n=A.T@K.T@l;n/=np.linalg.norm(n);planes.append(n);obs.append(uv)
planes=np.array(planes);_,sv,V=np.linalg.svd(planes);direction=V[-1];direction/=np.linalg.norm(direction);rhs=np.sum(planes*C[rows],axis=1);point=np.linalg.lstsq(np.vstack([planes,direction]),np.r_[rhs,0],rcond=None)[0]
G=np.load(O/'lower-plaza-coarse-sweep-private.npz');h=float(G['height']);P=[]
for i,uv in zip(rows,obs):
 d=np.c_[(uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(uv))]@A;v=C[i]+d*((h-C[i,1])/d[:,1])[:,None];P.extend(v)
P=np.array(P);center=P.mean(0);_,_,V=np.linalg.svd(P[:,[0,2]]-center[[0,2]]);axis=np.array([V[0,0],0,V[0,1]]);n=np.array([V[1,0],0,V[1,1]]);res=np.abs((P-center)@n)
dist=((P-center)@axis);lo,hi=np.percentile(dist,[5,95]);ends=np.array([center+axis*lo,center+axis*hi])
# Reprojection diagnostic of constrained inferred line.
errors=[]
for i,uv in zip(rows,obs):
 q=(ends-C[i])@A.T;p=q@K.T;p=p[:,:2]/p[:,2:3];delta=p[1]-p[0];er=np.abs(np.cross(delta,uv-p[0]))/np.linalg.norm(delta);errors.extend(er)
np.savez_compressed(O/'lower-plaza-curb-fit-private.npz',center=center,axis=axis,normal=n,ends=ends,sourceIntersections=P,triangulatedPoint=point,triangulatedDirection=direction,sourceRows=rows)
report={'limits':'Approximate training-only visible curb line. Constrained photometric plane depth is inferred; short-baseline triangulation may be unstable. No reserved source used to fit.','trainingPointCount':len(P),'constrainedLineLengthM':float(hi-lo),'medianCrossLineResidualM':float(np.median(res)),'p90CrossLineResidualM':float(np.percentile(res,90)),'trainingReprojectionMedianPx':float(np.median(errors)),'planeNormalSingularValues':sv.tolist(),'unconstrainedVerticalDirectionMagnitude':abs(float(direction[1]))}
(O/'lower-plaza-curb-fit-public.json').write_text(json.dumps(report,indent=2));print(report,flush=True)

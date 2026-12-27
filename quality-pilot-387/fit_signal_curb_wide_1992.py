"""Fit wider training source edge, allowing mild curvature. No reserve fit.
Project annotated image edge rays to inferred plaza plane, robust regression
in existing local curb coordinates; extent explicitly source constrained."""
import numpy as np,json
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'lower-plaza-curb-wide-camera-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];f=np.load(O/'lower-plaza-curb-fit-private.npz');base=f['ends'][0];F=f['axis'];N=f['normal'];h=base[1];m=json.load(open(O/'lower-plaza-curb-wide-training-marks-private.json'));x,y,X,Y=m['cropOriginalPixels'];pw,ph=m['previewSize'];P=[];row=[]
for i,marks in m['lines'].items():
 i=int(i);uv=np.array(marks,np.float64)*[(X-x)/pw,(Y-y)/ph]+[x,y];d=np.c_[(uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(uv))]@A;g=C[i]+d*((h-C[i,1])/d[:,1])[:,None];P.extend(g);row.extend([i]*len(g))
P=np.array(P);row=np.array(row);t=(P-base)@F;n=(P-base)@N
print('along range',np.percentile(t,[0,5,50,95,100]),'normal',np.percentile(n,[0,5,50,95,100]))
# Keep observed source line neighborhood and use normalized polynomial.
keep=(np.abs(n)<5)&(t>-30)&(t<60);t1=t[keep];n1=n[keep];s0=np.median(t1);scale=max(np.ptp(t1)/2,1);u=(t1-s0)/scale;X=np.c_[np.ones(len(u)),u,u*u]
weights=np.ones(len(u));q=np.linalg.lstsq(X,n1,rcond=None)[0]
for _ in range(8):
 e=X@q-n1;weights=np.minimum(1.,.5/np.maximum(np.abs(e),.01));q=np.linalg.lstsq(X*weights[:,None],n1*weights,rcond=None)[0]
e=np.abs(X@q-n1);support=e<1.2;assert support.sum()>=12
low,high=np.percentile(t1[support],[1,99]);tt=np.arange(low,high+.10,.20);nn=np.c_[np.ones(len(tt)),(tt-s0)/scale,((tt-s0)/scale)**2]@q;curve=base+tt[:,None]*F+nn[:,None]*N
np.savez_compressed(O/'lower-plaza-curb-wide-fit-private.npz',curve=curve,along=tt,normalOffset=nn,trainingPoints=P,trainingRows=row,axis=F,normal=N,base=base)
rep={'limits':'Wider training-only source edge rays on inferred plane. Smooth quadratic fit, loose robust weights; not surveyed geometry. Region extent based on support, source ground-height uncertainty remains.','trainingPoints':len(P),'inlierPoints':int(support.sum()),'lengthAlongM':float(high-low),'medianCrossCurveResidualM':float(np.median(e[support])),'p90ResidualM':float(np.percentile(e[support],90)),'maxNormalCurveDeviationM':float(np.max(np.abs(nn)))}
(O/'lower-plaza-curb-wide-fit-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)

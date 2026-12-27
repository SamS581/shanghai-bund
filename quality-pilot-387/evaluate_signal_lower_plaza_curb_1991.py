"""Independent reserve line comparison: source-inferred curb versus actual
model material-transition line. Does not assert survey-level accuracy."""
import numpy as np,json
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];f=np.load(O/'lower-plaza-curb-fit-private.npz');g=np.load(O/'lower-plaza-curb-model-audit-private.npz');p=f['ends'];n=f['normal'];a=g['samples'];old=[]
for t in np.unique(a[:,0]):
 q=a[a[:,0]==t];tr=[.5*(x+y) for x,y in zip(q[:-1],q[1:]) if {int(x[2]),int(y[2])}=={1,2}]
 if tr:
  x=min(tr,key=lambda a:abs(a[1]));c=p[0]*(1-t)+p[1]*t+n*x[1];c[1]=x[3];old.append(c)
old=np.array(old);assert len(old)>=3;center=old.mean(0);_,_,V=np.linalg.svd(old-center);axis=V[0];length=(old-center)@axis;oldends=np.array([center+axis*length.min(),center+axis*length.max()])
m=json.load(open(O/'lower-plaza-curb-reserve-marks-private.json'));x,y,X,Y=m['cropOriginalPixels'];pw,ph=m['previewSize'];rec=[]
for i in [64,66]:
 uv=np.array(m['lines'][str(i)],float)*[(X-x)/pw,(Y-y)/ph]+[x,y];out={}
 for name,P in [('currentModel',oldends),('inferredSourceLine',p)]:
  q=(P-C[i])@A.T;q=q@K.T;q=q[:,:2]/q[:,2:3];d=q[1]-q[0];e=np.abs(d[0]*(uv[:,1]-q[0,1])-d[1]*(uv[:,0]-q[0,0]))/np.linalg.norm(d)
  out[name]={'medianPxAt1800':float(np.median(e)),'p90Px':float(np.percentile(e,90))}
 out['reserve']=i;rec.append(out)
(O/'lower-plaza-curb-model-compare-public.json').write_text(json.dumps({'limits':'Actual original model material-transition samples versus inferred training line; approximate reserve curb annotations, short-baseline and limited samples. No geometry changed.','currentModelBorderSamples':len(old),'views':rec},indent=2));print(rec,flush=True)

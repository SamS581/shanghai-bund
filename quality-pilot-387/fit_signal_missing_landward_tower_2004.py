"""Triangulate a visible overlooked distant landward tower from six calibrated
training photos. No identity or building height assumed. Independent holdout
reserved for projection validation, not used in fitting."""
from pathlib import Path
import numpy as np,json,itertools
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];D=json.loads((R/'missing-landward-tower-training-marks-private.json').read_text());fit={}
for key in ('roofLeft','roofRight','logoCenter','shoulderLeft','shoulderRight'):
 obs=[]
 for k,r in D.items():
  i=int(k);p=np.array(r[key],float)/2+np.array(r['crop'][:2]);obs.append((i,p))
 H=np.zeros((3,3));b=np.zeros(3)
 for i,q in obs:
  d=np.r_[(q-K[:2,2])/K[0,0],1]@A;d/=np.linalg.norm(d);B=np.eye(3)-np.outer(d,d);H+=B;b+=B@C[i]
 p=np.linalg.solve(H,b)
 def err(x,obs=obs):
  ret=[]
  for i,q in obs:
   d=(x-C[i])@A.T;uv=d[:2]/d[2]*K[0,0]+K[:2,2];ret.extend(uv-q)
  return np.array(ret)
 p=least_squares(err,p,loss='soft_l1',f_scale=2.).x;e=np.linalg.norm(err(p).reshape(-1,2),axis=1);fit[key]={'point':p.tolist(),'errorsPx':e.tolist(),'depthsM':[float(((p-C[i])@A.T)[2])for i,_ in obs]};print(key,'depth',np.median(fit[key]['depthsM']),'mederr',np.median(e),flush=True)
r,l=np.array(fit['roofRight']['point']),np.array(fit['roofLeft']['point']);s1,s2=np.array(fit['shoulderLeft']['point']),np.array(fit['shoulderRight']['point']);rep={'trainingImages':len(D),'featureMedianPx':{k:float(np.median(v['errorsPx']))for k,v in fit.items()},'featureDepthMedianM':{k:float(np.median(v['depthsM']))for k,v in fit.items()},'roofFrontSpanM':float(np.linalg.norm(r-l)),'shoulderSpanM':float(np.linalg.norm(s2-s1)),'limits':'Six training source landmark manual marks on enlarged native perspective crops. Approximate full shape/identity not assumed. Independent reserve comparison pending.'};print(rep,flush=True);(R/'missing-landward-tower-fit-private.json').write_text(json.dumps(fit,indent=2));(R/'missing-landward-tower-fit-public.json').write_text(json.dumps(rep,indent=2))

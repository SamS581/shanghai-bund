"""Refine manually confirmed source-dusk luminous head centroids; keep
pole/arm geometry as inference. No ground truth lamp photometry."""
import numpy as np,json
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];M=json.loads((R/'northern-road-lamp-refined-marks-private.json').read_text());rows=M['rows'];res={}
for name,uv in M['tracks'].items():
 S=np.zeros((3,3));b=np.zeros(3)
 for i,u in zip(rows,uv):
  d=np.r_[u,1.]@np.linalg.inv(K).T@A;d/=np.linalg.norm(d);P=np.eye(3)-np.outer(d,d);S+=P;b+=P@C[i]
 p=np.linalg.solve(S,b);errs=[]
 for i,u in zip(rows,uv):
  q=(p-C[i])@A.T;assert q[2]>0;v=q[:2]/q[2]*K[0,0]+K[:2,2];errs.append(float(np.linalg.norm(v-u)))
 res[name]={'point':p.tolist(),'medianPixelError':float(np.median(errs)),'maxPixelError':max(errs),'sourcePixels':uv}
(R/'northern-road-lamp-refined-private.json').write_text(json.dumps(res,indent=2));print({k:{'medianPixelError':v['medianPixelError'],'maxPixelError':v['maxPixelError']}for k,v in res.items()})

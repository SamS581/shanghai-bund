"""Approximate visual marks in three separate source photographs; evaluate
triangulated roof landmarks without including holdout in the fit."""
import numpy as np,json
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];F=json.loads((R/'missing-landward-tower-fit-private.json').read_text());D=json.loads((R/'missing-landward-tower-holdout-marks-private.json').read_text());rows=[]
for k,v in D.items():
 i=int(k);err=[]
 for f,a in F.items():
  p=np.array(a['point']);q=(p-C[i])@A.T;uv=q[:2]/q[2]*K[0,0]+K[:2,2];obs=np.array(v[f])/2+np.array(v['crop'][:2]);err.append(float(np.linalg.norm(uv-obs)))
 rows.append({'holdoutView':len(rows)+1,'approximateMarkedFeatureCount':len(err),'medianReprojectionPx':float(np.median(err)),'maxReprojectionPx':max(err)})
rep={'results':rows,'limits':'Separate photographs excluded from triangulation. Approximate hand-marked image landmarks on enlarged crops; visual overlay is not a finished render nor proof of exact full tower geometry.'};print(rep,flush=True);(R/'missing-landward-tower-heldout-public.json').write_text(json.dumps(rep,indent=2))

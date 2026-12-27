"""Compare selected current-height curb candidate against independently
marked original source edge. No held-out fit; height kept current terrain."""
import numpy as np,json
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';g=np.load(O/'lower-plaza-curb-extension-audit-private.npz');Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];m=json.load(open(O/'lower-plaza-curb-reserve-marks-private.json'));x,y,X,Y=m['cropOriginalPixels'];pw,ph=m['previewSize'];P=np.c_[g['xz'][:,-2,0],g['groundY'][:,-2]+.13,g['xz'][:,-2,1]]
prior=json.load(open(O/'lower-plaza-curb-model-compare-public.json'))['views'];rec=[]
for i in [64,66]:
 q=(P-C[i])@A.T;uv=q@K.T;uv=uv[:,:2]/uv[:,2:3];v=np.array(m['lines'][str(i)],float)*[(X-x)/pw,(Y-y)/ph]+[x,y]
 c=uv.mean(0);_,_,V=np.linalg.svd(uv-c);e=np.abs((v-c)@V[-1]);r=next(a for a in prior if a['reserve']==i);rec.append({'reserve':i,'priorModelMedianPxAt1800':r['currentModel']['medianPxAt1800'],'inferredSourceHeightMedianPxAt1800':r['inferredSourceLine']['medianPxAt1800'],'actualGroundHeightExtensionMedianPxAt1800':float(np.median(e))})
(O/'lower-plaza-curb-extension-projection-public.json').write_text(json.dumps({'limits':'Approximate projected new curb top at existing modeled ground + 0.13m; no geometry surveyed or fit to reserved marks.','views':rec},indent=2));print(rec,flush=True)

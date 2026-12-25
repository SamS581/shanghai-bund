"""Audit source support at every 0.25 m physical walkway envelope location.
Compare fixed four-neighbor inverse-distance blend to a continuously
tapered four-neighbor selection: the fourth source weight tends to zero
as the fifth comes into the same distance. Source data remain private."""
from pathlib import Path
import numpy as np,json
p=Path('quality-pilot-387');m=json.load(open(p/'skyline-route-525/manifest-private.json'));poses=np.array([q['C'][2] for q in m['sources']]);walk=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);z=walk[:,0];D=np.abs(z[:,None]-poses[None,:]);ix=np.argsort(D,axis=1)[:,:5];d=np.take_along_axis(D,ix,axis=1)
w=1/(d[:,:4]+1.5)**1.75;old=w/w.sum(1,keepdims=True);t=np.clip((d[:,4:5]-d[:,:4])/np.maximum(1.5,.4*d[:,4:5]),0,1);t=t*t*(3-2*t);v=w*t;new=v/v.sum(1,keepdims=True)
def distribute(q):
 out=np.zeros(D.shape);np.put_along_axis(out,ix[:,:4],q,axis=1);return out
a=distribute(old);b=distribute(new);L0=np.abs(np.diff(a,axis=0)).sum(1);L1=np.abs(np.diff(b,axis=0)).sum(1);switch=(ix[:-1,3]!=ix[1:,3])&~np.all(np.sort(ix[:-1,:4],axis=1)==np.sort(ix[1:,:4],axis=1),axis=1)
report={'physicalEnvelopeSamples':len(z),'maxNearestSourceDistanceM':float(d[:,0].max()),'p95NearestSourceDistanceM':float(np.percentile(d[:,0],95)),'maxFourthSourceDistanceM':float(d[:,3].max()),'candidateSetSwitches':int(switch.sum()),'oldMaxWeightL1ChangePerQuarterM':float(L0.max()),'smoothMaxWeightL1ChangePerQuarterM':float(L1.max()),'oldMedianSetSwitchWeightL1Change':float(np.median(L0[switch])),'smoothMedianSetSwitchWeightL1Change':float(np.median(L1[switch])),'limits':'Analytical interpolation weights; no actual image or novel-view metric. Physical envelope is preliminary; source taper suppresses discrete fourth-source selection changes only. Actual renderer seam checks still required.'}
(p/'route-source-weight-audit-538.json').write_text(json.dumps(report,indent=2));print(report)

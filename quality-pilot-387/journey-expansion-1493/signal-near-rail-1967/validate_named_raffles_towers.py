"""Evaluate fixed named geometry on six held photos; never optimize any pose or geometry."""
import json,hashlib,numpy as np
from pathlib import Path
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
F=P/'named-raffles-towers-frozen-private.json';D=json.load(F.open());M=json.load((P/'named-raffles-roof-held-marks-private.json').open())
assert hashlib.sha256(F.read_bytes()).hexdigest()==M['modelFrozenSha256']
C={q['row']:q for q in json.load((R/'original-corridor-middle-low-context-holdout-cameras-private.json').open())}
assert all(q['part']=='holdout'for q in C.values())
out=[]
for name,t in D['towers'].items():
 xy=np.array(t['footprint']);points=np.c_[xy,np.full(len(xy),t['roofZ'])];rows=[];errs=[];up=[]
 for k,m in M['targets'][name].items():
  q=C[int(k)];o=B@np.array(q['cameraLocalM']);v=(points-o)@B@np.array(q['cameraFrame']).T
  pp=np.array(q['principal'])+q['focalPx']*v[:,:2]/v[:,2:];pp=pp[[np.argmin(pp[:,0]),np.argmax(pp[:,0])]]
  e=(pp-np.array(m))*650/q['focalPx'];err=np.linalg.norm(e,axis=1);errs.extend(err);up.extend(-e[:,1])
  rows.append({'row':k,'predicted':pp.tolist(),'marked':m,'normalizedEndpointError':err.tolist(),'upwardIntrusion':(-e[:,1]).tolist()})
 g=D['gatesAt650FocalPx'];metrics=dict(median=float(np.median(errs)),p90=float(np.percentile(errs,90)),maximum=float(max(errs)),maxPerViewMedian=float(max(np.median(r['normalizedEndpointError'])for r in rows)),maxUpwardIntrusion=float(max(up)))
 passed=metrics['median']<=g['medianMax'] and metrics['p90']<=g['p90Max'] and metrics['maximum']<=g['maxEndpointError'] and metrics['maxPerViewMedian']<=g['perViewMedianMax'] and metrics['maxUpwardIntrusion']<=g['maxUpwardRoofIntrusion']
 out.append({'target':name,'metrics':metrics,'passesSourceGate':passed,'views':rows});print(name,metrics,'pass',passed)
(P/'named-raffles-towers-held-validation-private.json').write_text(json.dumps(out,indent=2))

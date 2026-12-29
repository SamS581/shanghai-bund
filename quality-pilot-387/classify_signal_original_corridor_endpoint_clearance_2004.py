"""Classify actual last-region forward hits against the bounded target
endpoint, retaining the original ray results. Outside-target context is
not deleted or mistaken for a remaining obstruction of the corridor."""
import json,numpy as np,sys
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
P=R/(sys.argv[1] if len(sys.argv)>1 else 'original-corridor-six-region-strict-clearance-private.json')
A=json.load(open(P));G=np.array(json.load(open(R/'original-corridor-sixth-refined-deck-private.json'))['vertices']).reshape(-1,31,3)
out=[]
for q in A['failureRecords']:
 if q['region']!=5 or q['kind']!='forward':continue
 i,k=q['row'],q['cross'];p=G[i,k];e=G[-1,k];d=G[min(i+3,len(G)-1),15]-G[max(i-3,0),15];d[2]=0;d/=np.linalg.norm(d)
 dist=float((e-p)@d);remain=float((np.array(q['world'])-e)@d)
 if dist>=0 and remain>.05 and dist<1.5:out.append(dict(region=q['region'],row=i,cross=k,distanceToRouteEndM=dist,hitBeyondRouteEndM=remain,rawForwardHitDistanceM=q['distM'],object=q['object']))
result=dict(checked=A['checked'],exactGround=A['exactGround'],eyeClear=A['eyeClear'],rawForwardClear=A['forwardClear'],allInTargetForwardClear=A['forwardClear']+len(out),outsideTargetForwardHits=len(out),allSeamMaxM=max(A['seamM']),outsideTargetEvidence=out,limits='Actual static raycasts; the 1.5 m test can extend beyond target endpoint, where the walked route must stop. No scene objects modified; not an interactive runtime claim.')
(R/'original-corridor-six-region-bounded-clearance-private.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items()if k!='outsideTargetEvidence'})

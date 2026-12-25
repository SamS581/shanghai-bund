"""Fit repeated alternating straight/convex railing bays from existing
independent multi-view measured crest curves. Only training-supported phase
and shape are used; extrapolation is explicitly a repeated-style inference.
No heldout trace enters the fit."""
import json,numpy as np
from pathlib import Path
m=json.load(open('release382/Full-scene/scene-manifest.json'));r=m['railDetail'];p=Path('quality-pilot-387');a=json.load(open(p/'rail-lamp-anchors-497.json'));lamps=sorted([[(q['lo'][0]+q['hi'][0])/2,-(q['lo'][1]+q['hi'][1])/2] for q in a if q['name'].startswith('lamp pole')],key=lambda v:v[1])
curves=[np.array(r['curve'])]+[np.array(q['curve']) for q in r['segments']];local=np.array(json.load(open(p/'rail-crops-490/curve-fit-private.json'))['curveWorldM']);curves.append(local[:,[2,0]])
T=np.linspace(0,1,41);groups={0:[],1:[]};summary=[]
for C in curves:
 for i,(A,B) in enumerate(zip(lamps[:-1],lamps[1:])):
  if not 14<=i<=40 or not 7.5<B[1]-A[1]<12.5:continue
  v=C[(C[:,0]>=A[1])&(C[:,0]<=B[1])]
  if len(v)<5:continue
  t=(v[:,0]-A[1])/(B[1]-A[1]);offset=v[:,1]-(A[0]+(B[0]-A[0])*t)
  # Only physical observations over at least a quarter of one bay.
  if t.max()-t.min()<.24:continue
  vals=np.interp(T,t,offset,left=np.nan,right=np.nan)
  groups[i%2].append(vals);summary.append({'parity':i%2,'span':float(t.max()-t.min()),'offsetRangeM':[float(offset.min()),float(offset.max())]})
profile={}
for phase,rows in groups.items():
 a=np.asarray(rows);# Use symmetric shape only where supported by training counterparts.
 b=np.concatenate([a,a[:,::-1]],0);count=np.sum(np.isfinite(b),0)
 med=np.array([np.median(b[np.isfinite(b[:,i]),i]) if count[i]>=3 else np.nan for i in range(len(T))]);valid=np.isfinite(med);med=np.interp(T,T[valid],med[valid]);med[0]=med[-1]=-.12;med=np.clip(med,-.55,1.65)
 profile[str(phase)]={'samples':[[float(t),float(x)] for t,x in zip(T,med)],'sourceIntervals':len(rows),'supportCounts':count.tolist()}
report={'profile':profile,'trainingIntervals':summary,'phaseRule':'Known continuous northern lamp sequence alternates convex odd intervals and straighter even intervals, as supported by earlier measured sections. Missing-gap south and prior directly measured sections are not extrapolated.','limits':'Repeated inferred geometry; not independently measured at each bay. Validate against wholly withheld camera views before selection.'}
(p/'rail-bay-497-profile.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

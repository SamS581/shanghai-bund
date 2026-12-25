"""Reduce adjacent identical licensed scan reuse. Positions, number of people,
scale/pose of the template, and template population counts remain unchanged.
This is anonymous synthetic crowd arrangement, not tracking real people."""
import json,numpy as np
from pathlib import Path
p=Path('quality-pilot-387');rows=json.load(open(p/'hsrd-508-lod1-instance-positions-private.json'));a=np.asarray([x['location'] for x in rows]);types=[x['scan'].split()[-1] for x in rows];names=sorted(set(types));id=np.array([names.index(x) for x in types]);orig=id.copy();d=np.linalg.norm(a[:,None,:2]-a[None,:,:2],axis=-1);W=np.where((d>0)&(d<12),1/(d+1)**2,0);I,J=np.where(np.triu((d<7)&(d>0),1));before=int(np.sum(id[I]==id[J]));rng=np.random.default_rng(534)
def energy(ids):return float(np.sum(W*(ids[:,None]==ids[None,:]))/2)
old=energy(id);accepted=0
for _ in range(35000):
 i,j=rng.integers(len(id),size=2)
 if i==j or id[i]==id[j]:continue
 x,y=id[i],id[j];delta=(W[i]@((id==y).astype(float)-(id==x).astype(float)))+(W[j]@((id==x).astype(float)-(id==y).astype(float)))-2*W[i,j]
 if delta< -1e-8:id[i],id[j]=y,x;accepted+=1
assert np.array_equal(np.bincount(id,minlength=len(names)),np.bincount(orig,minlength=len(names)))
changes=[{'instance':q['instance'],'oldScan':names[orig[i]],'newScan':names[id[i]]} for i,q in enumerate(rows) if orig[i]!=id[i]]
rep={'instances':len(rows),'templates':len(names),'nearPairsWithin7M':len(I),'identicalPairsBefore':before,'identicalPairsAfter':int(np.sum(id[I]==id[J])),'weightedRepetitionBefore':old,'weightedRepetitionAfter':energy(id),'reassignedInstances':len(changes),'acceptedSwaps':accepted,'limits':'Existing licensed static scans; no new people, no motion/identity inference. Population and positions unchanged. Actual eye-level visual check needed.'}
(p/'crowd-diversity-534-map-private.json').write_text(json.dumps(changes,indent=2));(p/'crowd-diversity-534-report.json').write_text(json.dumps(rep,indent=2));print(rep)

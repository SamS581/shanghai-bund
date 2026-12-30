"""Fixed fresh whole-photo held material source evaluation; same UV support
and same source registration for old unscaled raw atlas versus new observed
color. No actual rendered light inference, no tuning."""
import json,numpy as np,hashlib
from pathlib import Path
from PIL import Image
from prepare_magnolia_direct_source_atlas import observed,prior_texture
P=Path.cwd();f=P/'magnolia-direct-observed-dusk-frozen-private.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='b8cd5d54e89351224515e8fd3c450d60482e8b585760c71721290fec7e6eaad0';D=json.load(f.open());g=D['gate'];C={q['row']:q for q in json.load((P/'magnolia-holdout-cameras-private.json').open())};M=json.load((P/'magnolia-material-held-marks-private.json').open());G=json.load((P/'magnolia-material-held-grid-private.json').open());assert sorted(map(int,M))==sorted(g['heldRows']);out=[]
for rec in D['faces']:
 face=rec['face'];name=P/f'magnolia-direct-observed-dusk-face{face}-private.png';assert hashlib.sha256(name.read_bytes()).hexdigest()==rec['sha256'];new=np.asarray(Image.open(name))/255.;old=prior_texture(face);rows=[]
 for r,mark in M.items():
  c=C[int(r)];assert c['role']=='holdout';rgb,ok=observed(face,c,mark,G[r],'holdout');mask=ok&(new[...,3]>.99);n=int(mask.sum());
  if n<g['minHeldTexelsPerFaceRow']:continue
  e0=float(np.mean(abs(old[mask]-rgb[mask])));e1=float(np.mean(abs(new[...,:3][mask]-rgb[mask])));q=dict(row=int(r),texels=n,oldRawMae=e0,newObservedMae=e1,relativeChange=(e1-e0)/e0);rows.append(q);print(face,q,flush=True)
 e0=np.average([r['oldRawMae']for r in rows],weights=[r['texels']for r in rows]);e1=np.average([r['newObservedMae']for r in rows],weights=[r['texels']for r in rows]);improved=sum(r['relativeChange']<0 for r in rows);passed=rec['strictTexels']>=g['minStrictTexelsPerFace']and len(rows)>=g['minHeldRowsPerFace']and improved>=g['minImprovedRowsPerFace']and (e0-e1)/e0>=g['minRelativeHeldRawColorImprovement']and max(r['relativeChange']for r in rows)<=g['maxPerHeldRelativeRegression'];out.append(dict(face=face,rows=rows,weightedOldMae=float(e0),weightedObservedMae=float(e1),relativeImprovement=float((e0-e1)/e0),improvedRows=improved,passed=bool(passed)))
print([(r['face'],r['relativeImprovement'],r['passed'])for r in out]);(P/'magnolia-direct-observed-dusk-held-validation-private.json').write_text(json.dumps(dict(faces=out,qualifiedFaces=[r['face']for r in out if r['passed']],limits='Fresh held raw source appearance comparison on identical strict support. Not actual rendered lighting or physical albedo. No after-held tuning.'),indent=2))

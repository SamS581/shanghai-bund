"""Held source color diagnostic at frozen coarse native U station.
No held fitting; training robust median is evidence for mask rejection only,
actual physical granite fallback requires separate raw render comparison."""
import hashlib,json,numpy as np
from pathlib import Path
from PIL import Image
P=Path.cwd()
assert hashlib.sha256((P/'native-seat-front-cleaner-mask-candidate-private.png').read_bytes()).hexdigest()=='877c1f42420c21cfe9d27ddd6829bf56ecbadb28b144b948981aa1b3c34fd83d'
assert hashlib.sha256((P/'native-seat-stone-source-training-frozen-private.json').read_bytes()).hexdigest()=='7784ca177ceb65c91227f7c02c6c8bf02f4beedc6d93a991a1ebbb31735bd21d'
# Load sampler definitions only, never rerun or rewrite training/mask.
code=(P/'qualify_native_seat_stone_mask.py').read_text().split('train1=sample')[0];exec(compile(code,'qualify_native_seat_stone_mask.py','exec'))
D=json.load((P/'native-seat-stone-source-training-frozen-private.json').open());bins={q['bin']:q for q in D['bins']};held1=paired(json.load((P/'nearfield-seat-wall-held-marks-private.json').open()));held1={k:v for k,v in held1.items() if k=='79'}
held=sample('holdout',held1,json.load((P/'nearfield-heritage-holdout-cameras-private.json').open()),'nearfield-heritage-{row}-{role}-private.jpg')
# Alternate virtual crop same unchanged source camera; use dedicated fixed filename.
held+=sample('holdout',paired(json.load((P/'nearfield-seat-wall-target-held-marks-private.json').open())),json.load((P/'nearfield-wall-target-held-cameras-private.json').open()),'nearfield-wall-target-{row}-held-private.jpg')
atlas=np.asarray(Image.open(P/'native-seat-front-atlas-private.jpg').convert('RGB'),float)/255;old=np.asarray(Image.open(P/'native-seat-front-mask-private.png').convert('L'))>128;new=np.asarray(Image.open(P/'native-seat-front-cleaner-mask-candidate-private.png').convert('L'))>128;removed=old&~new;H,W=removed.shape;out=[]
for q in held:
 if q['bin']not in bins:continue
 x=int(q['U']*W);a=max(0,x-4);b=min(W,x+5);m=removed[H*3//10:H*7//10,a:b]
 if m.sum()<12:continue
 at=np.median(atlas[H*3//10:H*7//10,a:b][m],axis=0);g=np.asarray(bins[q['bin']]['trainingMedianRGB']);ref=np.asarray(q['RGB'])
 out.append(dict(**q,removedAtlasTexels=int(m.sum()),atlasMedianRGB=at.tolist(),oldMAE=float(abs(at-ref).mean()),trainingStoneMAE=float(abs(g-ref).mean())))
rows=[]
for row in sorted(set(x['row']for x in out)):
 a=[x for x in out if x['row']==row];rows.append(dict(row=row,n=len(a),priorMean=float(np.mean([x['oldMAE']for x in a])),cleanStoneProxyMean=float(np.mean([x['trainingStoneMAE']for x in a]))))
passed=len(rows)>=2 and len(out)>=4 and all(q['cleanStoneProxyMean']<=1.03*q['priorMean']for q in rows)and sum(q['trainingStoneMAE']for q in out)<=.90*sum(q['oldMAE']for q in out)
report=dict(heldCleanSourceSamples=len(held),testedRemovedRegions=len(out),views=rows,correspondences=out,passSourceAppearanceGate=bool(passed),limits='Independent source color corroborates rejection of suspect dark prior atlas, not proof of physical albedo or fallback actual color. Separate matched actual render needed. No mask tuning.')
(P/'native-seat-stone-held-mask-validation-private.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='correspondences'})

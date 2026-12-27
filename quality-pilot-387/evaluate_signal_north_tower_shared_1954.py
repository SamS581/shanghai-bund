"""Actual geometry integration in selected CP937 material modes; compare two dusk source
rectangles against prior absence. Mode sync verified by exact geometry hashing."""
import json,numpy as np
from pathlib import Path
from PIL import Image
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-tower-shared-1954';T=J/'signal-north-construction-1951';W=J/'signal-north-water-1951';A=J/'signal-reintegrated-context-1941';C=J/'signal-north-canopy-render-1947'
def im(p):return np.asarray(Image.open(p).convert('RGB'),float)/255
cases=[(57,A/'north-context-reserve57-private.png',C/'source57-candidate.png',(765,222,804,304)),(45,W/'water-reserve-45-private.png',T/'source45-baseline.png',(47,216,83,297))]
out={'limits':'Local reserve source-defined tower rectangles; actual dusk raw renders. Row57 baseline is original selected CP937. Row45 earlier empty baseline uses provisional global-balanced water but tower-region area above shore is not materially affected; other whole scene comparisons not directly attributed. Day/night same geometry, appearance unverified against same construction date.','sourceTests':[]}
for i,src,old,box in cases:
 x0,y0,x1,y1=box;v=[im(p)[y0:y1,x0:x1] for p in (src,old,O/f'dusk-source{i}.png')];a=float(abs(v[1]-v[0]).mean());b=float(abs(v[2]-v[0]).mean());out['sourceTests'].append({'row':i,'priorMAE':a,'candidateMAE':b,'improvementPct':100*(a-b)/a})
expected=json.load(open(J/'signal-north-integrated-1953/tower-shared-geometry-hashes-public.json'));out['sharedModes']={}
for mode in ['day','dusk','night']:
 p=O/f'{mode}-tower-shared-public.json'
 if p.exists():
  q=json.load(open(p));out['sharedModes'][mode]={'exactGeometryAndMatrixHashes':q['instances']==expected,'actualViews':q['views']}
out['select']=all(x['improvementPct']>0 for x in out['sourceTests']) and all(x['exactGeometryAndMatrixHashes'] for x in out['sharedModes'].values())
(O/'tower-shared-evaluation-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

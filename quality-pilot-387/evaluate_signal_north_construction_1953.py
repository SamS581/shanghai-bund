"""Source-defined skyline pixels on two local reserve photographs. Actual same-camera
render comparisons, no candidate-defined crop or claim of surveyed geometry."""
import json,numpy as np
from pathlib import Path
from PIL import Image
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-construction-1951';A=J/'signal-reintegrated-context-1941';W=J/'signal-north-water-1951'
cases=[(57,A/'north-context-reserve57-private.png',W/'source57-balanced-water.png',O/'source57-construction.png',(765,222,804,304)),(45,W/'water-reserve-45-private.png',O/'source45-baseline.png',O/'source45-construction.png',(47,216,83,297))]
rep={'limits':'New local reserve viewpoints excluded from tower fit and bake. Source-defined outline+roof+base rectangle; actual raw renders; surrounding small structures may overlap. Prior global photo use unknown. No photorealism or actual construction engineering claim.','comparisons':[]}
for row,src,old,new,b in cases:
 a=[np.asarray(Image.open(p).convert('RGB'),float)/255 for p in (src,old,new)];assert a[0].shape==a[1].shape==a[2].shape
 x0,y0,x1,y1=b;crop=[z[y0:y1,x0:x1] for z in a]
 p=float(np.abs(crop[1]-crop[0]).mean());q=float(np.abs(crop[2]-crop[0]).mean());pw=float(np.abs(a[1]-a[0]).mean());qw=float(np.abs(a[2]-a[0]).mean())
 rep['comparisons'].append({'row':row,'sourceROI':b,'priorMAE':p,'candidateMAE':q,'improvementPct':100*(p-q)/p,'priorWholeMAE':pw,'candidateWholeMAE':qw,'wholeImprovementPct':100*(pw-qw)/pw})
rep['select']=all(x['improvementPct']>0 for x in rep['comparisons'])
(O/'construction-fixed-region-evaluation-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))

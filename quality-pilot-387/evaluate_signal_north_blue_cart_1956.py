"""Actual local fixture comparison with two source-defined reserve rectangles.
Source photos excluded from cart fit/bake; global prior source use unknown."""
import json,numpy as np
from pathlib import Path
from PIL import Image
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-vendor-fixtures-1954';A=J/'signal-reintegrated-context-1941';B=J/'signal-north-tower-shared-1954'
def im(p):return np.asarray(Image.open(p).convert('RGB'),float)/255
def region(x,box):
 a,b,c,d=box;return x[b:d,a:c]
def check(row,a,b,c,label):
 p=float(abs(a-b).mean());q=float(abs(a-c).mean());return {'row':row,'region':label,'priorMAE':p,'candidateMAE':q,'improvementPct':100*(p-q)/p}
a,b,c=[im(p)for p in [A/'north-context-reserve57-private.png',B/'dusk-source57.png',O/'source57-blue-cart.png']]
results=[]
for l,bx in [('source cart interior',(161,346,220,385)),('wider source cart context',(130,330,252,411))]:results.append(check(57,*[region(x,bx)for x in [a,b,c]],l))
box=(198,323,267,365);a=region(im(O/'source60-cart-reserve-private.png'),box);b=im(O/'source60-cart-baseline.png');c=im(O/'source60-cart-candidate.png');assert a.shape==b.shape==c.shape,(a.shape,b.shape,c.shape)
results.append(check(60,a,b,c,'source cart context crop'))
out={'limits':'Two local source photographs, source-defined cart region or context, actual raw physical render. Dynamic people may affect metrics; separate real walking view.','tests':results,'selected':all(x['improvementPct']>0 for x in results)}
(O/'blue-cart-evaluation-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

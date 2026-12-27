"""Actual source-defined validation of shade/cabinets in reserve rows57,60.
Separate stage improvements and combined context; dynamic people not copied."""
import json,numpy as np
from pathlib import Path
from PIL import Image
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-vendor-fixtures-1954';A=J/'signal-reintegrated-context-1941'
def im(p):return np.asarray(Image.open(p).convert('RGB'),float)/255
def crop(a,b):x,y,u,v=b;return a[y:v,x:u]
def test(row,box,name,src,prior,can,all):
 old=abs(src-prior).mean();ca=abs(src-can).mean();new=abs(src-all).mean()
 return {'row':row,'sourceROI':box,'region':name,'priorMAE':float(old),'canopyMAE':float(ca),'allFixturesMAE':float(new),'canopyVsPriorPct':float(100*(old-ca)/old),'allVsPriorPct':float(100*(old-new)/old),'allVsCanopyPct':float(100*(ca-new)/ca)}
a=[im(p) for p in [A/'north-context-reserve57-private.png',O/'source57-blue-cart.png',O/'source57-blue-cart-canopy.png',O/'source57-all-fixtures.png']]
out={'limits':'Actual raw source-defined shade/cabinet interior and combined context; moving crowds and source occlusion remain. Row60 independently withheld local source crop, source57 full photo. No personal position copies or photorealism claim.','tests':[]}
for bx,name in [((350,337,409,366),'shade'),((374,365,427,415),'cabinet'),((331,322,433,420),'combined')]:out['tests'].append(test(57,bx,name,*[crop(x,bx)for x in a]))
box=(314,322,370,365);b=[crop(im(O/'source60-cart-reserve-private.png'),box),*[im(O/f'source60-fixtures-{k}.png') for k in ['baseline','canopy','all']]]
assert all(x.shape==b[0].shape for x in b)
out['tests'].append(test(60,box,'combined',*b))
out['selectAll']=all(x['allVsPriorPct']>0 for x in out['tests']) and out['tests'][-1]['allVsCanopyPct']>0
(O/'shade-cabinets-evaluation-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

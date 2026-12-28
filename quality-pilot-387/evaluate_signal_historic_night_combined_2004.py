"""Public CC0 historical source-domain comparison on matched physical views.
This is training-source appearance confirmation, not a held-out quality claim."""
from pathlib import Path
from PIL import Image
import numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');P=R/'heritage-night-public-references'
def im(f):return np.array(Image.open(f).convert('RGB').resize((850,566)),np.float32)/255
before=im(R/'heritage-combined-prior-actual-private.png');after=im(R/'heritage-combined-projected-actual-private.png');source=im(P/'hsbc-customs-2014-luyken.jpg')
res={}
for k in ('dome','clock'):
 a=np.asarray(Image.open(P/f'hsbc-customs-{k}-night-appearance.png').getchannel('A').resize((850,566)),np.float32)/255
 region=a>.8
 res[k]={'pixels':int(region.sum()),'priorMAE':float(abs(before-source)[region].mean()),'candidateMAE':float(abs(after-source)[region].mean()),'priorMedianRGB':np.median(before[region],0).tolist(),'candidateMedianRGB':np.median(after[region],0).tolist(),'sourceMedianRGB':np.median(source[region],0).tolist()}
res['limits']='CC0 training source only, approximate camera fit and partial foreground occlusion. Pixel error includes geometry discrepancies, cannot establish held-out quality.'
print(json.dumps(res,indent=2));(R/'heritage-combined-comparison-private.json').write_text(json.dumps(res,indent=2))

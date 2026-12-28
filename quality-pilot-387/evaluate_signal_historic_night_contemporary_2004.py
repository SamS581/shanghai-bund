"""Matched contemporary training-source comparison, not a held-out claim."""
from pathlib import Path
from PIL import Image
import numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');P=R/'heritage-night-public-references'
def im(f):return np.array(Image.open(f).convert('RGB').resize((1100,480)),np.float32)/255
before=im(R/'heritage-contemporary-prior-actual-private.png');after=im(R/'heritage-contemporary-contemporary-actual-private.png');source=im(P/'bund-2026-dvtor8303.jpg')
res={}
for k in ('dome','clock'):
 a=np.asarray(Image.open(P/f'hsbc-customs-{k}-contemporary-appearance.png').getchannel('A').resize((1100,480)),np.float32)/255;region=a>.8
 res[k]={'pixels':int(region.sum()),'priorMAE':float(abs(before-source)[region].mean()),'candidateMAE':float(abs(after-source)[region].mean()),'priorMedianRGB':np.median(before[region],0).tolist(),'candidateMedianRGB':np.median(after[region],0).tolist(),'sourceMedianRGB':np.median(source[region],0).tolist()}
res['limits']='CC0 training source only, approximate far camera fit; source date is contemporary but exact exposure and atmospheric conditions differ.'
print(json.dumps(res,indent=2));(R/'heritage-contemporary-comparison-private.json').write_text(json.dumps(res,indent=2))

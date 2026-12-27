"""Raw same-camera targeted night hue and ground preservation checks.
The nearby source camera is only approximate. Do not report aligned image error.
"""
from pathlib import Path
from PIL import Image
import numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-night-city-lighting-1927';O=J/'signal-night-heritage-material-1936'
R=json.load(open(A/'nearby-warm-architecture-color-public.json'));t=np.asarray(R['medianNormalizedDisplayRGB'])
pairs=[('north-walking',A/'baseline-north.png',O/'walking-north-candidate.png',[160,210,375,300],[240,492,720,600]),('nearby-approx-source',O/'upperpath-source-baseline.png',O/'upperpath-source-candidate.png',[0,195,230,345],[180,492,620,600])]
rep={'limits':'Fixed actual render pairs: colors from four nearby training photos as approximate appearance target; not same-coordinate source pixel error. Walking baseline differs in texture limit/adaptive threshold, approximate source pair matched exact settings. Source pose only hand-constrained with one reserved landmark. Ground statistic descriptive. No geometry changes.', 'sourceWarmNormalizedMedian':t.tolist(),'views':[]}
for name,x,y,bb,gg in pairs:
 b=np.asarray(Image.open(x).convert('RGB'),float)/255;c=np.asarray(Image.open(y).convert('RGB'),float)/255
 assert b.shape==c.shape
 x0,y0,x1,y1=bb;z=b[y0:y1,x0:x1];m=(z.mean(2)>.20)&(z.max(2)-z.min(2)<.24)
 def stat(a):
  v=a[y0:y1,x0:x1][m];q=np.median(v/np.maximum(v[:,:1],1e-6),axis=0)
  x0g,y0g,x1g,y1g=gg;ground=a[y0g:y1g,x0g:x1g]@np.array([.2126,.7152,.0722])
  return {'normalizedMedianRGB':q.tolist(),'targetHueL1':float(np.mean(abs(q-t))),'medianRGB':np.median(v,axis=0).tolist(),'groundMedianLuma':float(np.median(ground))}
 rep['views'].append({'view':name,'fixedMaskPixels':int(m.sum()),'baseline':stat(b),'candidate':stat(c)})
(O/'heritage-night-evaluation-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))

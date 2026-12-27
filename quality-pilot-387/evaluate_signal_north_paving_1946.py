"""Raw local reserve57 ground-region comparison for source-native periodic paving.
Mask from source perspective and color only, fixed across variants; moving people may remain.
"""
import json,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
from scipy.ndimage import gaussian_filter,sobel
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-paving-1945';A=J/'signal-reintegrated-context-1941'
a=np.asarray(Image.open(A/'north-context-reserve57-private.png').convert('RGB'),dtype=float)/255;b=np.asarray(Image.open(O/'source57-baseline.png').convert('RGB'),float)/255;c=np.asarray(Image.open(O/'source57-candidate.png').convert('RGB'),float)/255
assert a.shape==b.shape==c.shape
m=Image.new('L',(a.shape[1],a.shape[0]));ImageDraw.Draw(m).polygon([(0,455),(120,381),(200,343),(363,345),(520,435),(740,585),(750,599),(0,599)],fill=255)
mask=np.asarray(m)>0
lum=a@np.array([.2126,.7152,.0722]);color=(a.max(2)-a.min(2)<.18)&(lum>.28)&(lum<.86);static=mask&color
def stat(v,m):
 x=np.abs(v-a)[m].mean()
 q=v@np.array([.2126,.7152,.0722]);d=np.abs(gaussian_filter(q,1)-gaussian_filter(lum,1))[m].mean()
 return {'RGBMAE':float(x),'lumaLowpassMAE':float(d)}
result={}
for k,M in [('fixedGroundRegion',mask),('sourceNeutralPavingSubset',static),('whole',np.ones(mask.shape,bool))]:
 old=stat(b,M);new=stat(c,M);result[k]={'maskPixels':int(M.sum()),'old':old,'new':new,'improvementPct':{n:100*(old[n]-new[n])/max(old[n],1e-8)for n in old}}
rep={'limits':'Actual raw identical camera and prior material scene; fixed source-only ground polygon and neutral luminance subset may include moving people. Source57 excluded from local stripe material fitting, prior global asset use unknown. No photorealism claim.','regions':result}
(O/'source57-ground-evaluation-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))

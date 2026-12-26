"""Full-quality water benchmark with predeclared static-water boxes, same
render settings, and multiscale metrics to distinguish actual moving ripples
from low-frequency color/reflection positioning. Fit source65; reserves62/70.
"""
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter
import numpy as np,json
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-water-reflection-1689';rows=[]
# All regions drawn from actual reference geometry, not chosen from render
# candidate improvement. Exclude pole, moored boats, people, and deck.
R={65:[(20,376,345,451),(435,376,590,447)],62:[(25,375,400,503),(475,376,700,494)],70:[(20,375,335,510)]}
for i,boxes in R.items():
 p=O/f'source{i}-satin-full.png'
 if not p.exists():continue
 im=[np.asarray(Image.open(path).convert('RGB'),np.float32)/255 for path in (O/f'source{i}-east-photo-private.jpg',O/f'source{i}-base-full.png',p)]
 m=np.zeros((600,900),bool)
 for x,y,X,Y in boxes:m[y:Y,x:X]=True
 vals={}
 for sig in (1.2,5,10,16):
  a,b,c=[gaussian_filter(q,(sig,sig,0))for q in im];o=float(np.abs(a[m]-b[m]).mean());n=float(np.abs(a[m]-c[m]).mean());vals[str(sig)]={'base':o,'satin':n,'improvementPct':100*(o-n)/o}
 a,b,c=im;rows.append({'camera':i,'reserve':i!=65,'waterBoxes':boxes,'pixelCount':int(m.sum()),'waterMultiScaleMAE':vals,'wholeMAE':[float(np.abs(a-b).mean()),float(np.abs(a-c).mean())]})
r={'rows':rows,'limits':'Actual 900x600 10 sample tests. Fine-scale error includes stochastic water wave patterns and image noise; broader filters assess approximate authentic reflected color and distribution. No geometry or water datum change. Candidate only selected if visual realism and multiple independent reserve views support it.'}
(O/'water-reflection-native-eval-public.json').write_text(json.dumps(r,indent=2));print([(q['camera'],{k:round(v['improvementPct'],1)for k,v in q['waterMultiScaleMAE'].items()},q['wholeMAE'])for q in rows])

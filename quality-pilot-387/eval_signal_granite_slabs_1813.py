"""Actual independent rendered comparisons, fixed source-supported deck region.
Broad and native-scale RGB errors plus gradient statistics. No claim of realism from metric alone.
"""
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter,binary_erosion
import numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-granite-slab-render-1811';G=J/'signal-deck-native-ground-1808';V=np.load(G/'selected-deck-grid-private.npz')['V'];cams={q['row']:q for q in json.load(open(J/'signal-south-parapet-views-1769/parapet-camera-public.json'))['views']};cams.update({q['row']:q for q in json.load(open(J/'signal-south-parapet-next-1773/parapet-camera-public.json'))['views']if q['row']>=81});crop=[0,490,1100,830];res=[79,85];W,H=1100,340
def project(i,p):
 q=cams[i];c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=p-c;z=v@f;return np.stack([(q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z],-1)-np.array(crop[:2]),z
out={'limits':'Same exact geometric deck projection on two withheld whole-photo reserve cameras, neutral static-ground proxy, moving figures may remain. Fixed geometry unchanged. Texture gradient error measured across both neighbors within mask; spatially randomized real stone patches cannot be expected to match each exact stain. Broad and native errors considered separately.','rows':[]}
im=Image.new('RGB',(1650,2*195));draw=ImageDraw.Draw(im)
for k,i in enumerate(res):
 ref=Image.open(O/f'{i}-reference-private.png').convert('RGB');a=np.asarray(ref,float)/255;mask=Image.new('L',(W,H));dr=ImageDraw.Draw(mask)
 for j in range(V.shape[0]-1):
  for l in range(V.shape[1]-1):
   p=np.array([V[j,l],V[j+1,l],V[j+1,l+1],V[j,l+1]]);xy,d=project(i,p)
   if d.min()>1:dr.polygon([tuple(q)for q in xy],fill=1)
 mask=np.asarray(mask)>0
 # Neutral pavement and source region away from foreground figures/edge; same mask for every variant.
 mask&=(a.max(2)-a.min(2)<.16)&(a.mean(2)>.20)&(a.mean(2)<.86);mask=binary_erosion(mask,iterations=2)
 # A per-image near-ground crop still includes people. Keep reported mask fixed and limitation explicit.
 row={'reserve':i,'fixedStaticGroundProxyPixels':int(mask.sum()),'variants':{}}
 for j,lab in enumerate(['reference','baseline','candidate']):
  if lab=='reference':pic=ref
  elif (O/f'{i}-{lab}.png').exists():pic=Image.open(O/f'{i}-{lab}.png').convert('RGB')
  else:continue
  draw.text((j*550+4,k*195+4),f'{i} {lab}',fill='white');im.paste(pic.resize((550,170)),(j*550,k*195+21))
  if j:
   x=np.asarray(pic,float)/255;e=np.abs(x-a);broad=np.abs(gaussian_filter(x,(2,2,0))-gaussian_filter(a,(2,2,0)));bx=x.mean(2);ay=a.mean(2);h=bx-gaussian_filter(bx,2);h0=ay-gaussian_filter(ay,2)
   row['variants'][lab]={'wholeMAE':float(e.mean()),'groundRawMAE':float(e[mask].mean()),'groundBroadMAE':float(broad[mask].mean()),'groundHighFreqStd':float(h[mask].std()),'referenceHighFreqStd':float(h0[mask].std())}
 out['rows'].append(row)
(O/'granite-evaluation-public.json').write_text(json.dumps(out,indent=2));im.save(O/'granite-holdout-comparison-private.jpg',quality=94);print(json.dumps(out,indent=2))

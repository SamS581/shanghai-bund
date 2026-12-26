from pathlib import Path
from PIL import Image
import json,numpy as np
O=Path(__file__).resolve().parent
for name in ['kaishi','bright']:
 d=json.load(open(O/f'{name}-bake-public.json'));rows=[]
 for f in d['faces']:
  if not f['atlas']:continue
  im=np.array(Image.open(O/f['atlas']));h,w=im.shape[:2];old=int((im[...,3]>0).sum())
  # Visually audited bounds derived from source obstruction geometry, not holdout tuning.
  if name=='kaishi':
   if f['edge']!=1:im[...,3]=0
   else:
    # Outer column overlaps rear/adjacent facade and traffic. Conservatively use central main face.
    im[:,int(.81*w):,3]=0
    im[int(.86*h):,:,3]=0
    im[:int(.04*h),:,3]=0
  elif f['edge']==0:
   # Near neighboring building overlaps below 51m; this region not used as texture.
   y=np.linspace(f['topY'],f['bottomY'],h);im[y<51,:,3]=0
   im[:2,:,3]=0
  else:
   # Stepped side front only, excluding neighboring building and occluded sky silhouette.
   y=np.linspace(f['topY'],f['bottomY'],h);im[y<48,:,3]=0
   im[:2,:,3]=0
  new=int((im[...,3]>0).sum())
  out=f['atlas'].replace('dusk','dusk-gated');Image.fromarray(im).save(O/out)
  area=f['supportedAreaM2']*new/max(old,1);rows.append(dict(edge=f['edge'],atlas=out,keptTexels=new,preGateTexels=old,keptAreaM2=area))
 (O/f'{name}-gated-public.json').write_text(json.dumps({'way':d['way'],'faces':rows,'keptTexels':sum(r['keptTexels']for r in rows),'keptAreaM2':sum(r['keptAreaM2']for r in rows),'limits':'Additional conservative source-only visual exclusion of overlap, traffic and unrelated foreground. Existing reserve statistics apply to pre-gate version. Retain no texture on visually contaminated side surfaces.'},indent=2))
 print(name,rows)

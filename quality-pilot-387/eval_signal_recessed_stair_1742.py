"""Descriptive fixed source-visible cavity regions; whole local source photos
69/70 not used to fit this structure. No claim photometric calibration."""
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
import numpy as np,json
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-upper-paving-material-1735';P=J/'signal-native-stone-render-1737';O=J/'signal-recessed-stair-render-1742'
polys={69:[(470,148),(610,148),(760,400),(840,590),(625,590),(520,360)],70:[(515,220),(650,220),(730,492),(480,492)]};rows=[]
for i,poly in polys.items():
 ref=np.asarray(Image.open(A/f'reserve{i}-actual-stone-photo-private.jpg').convert('RGB'),float)/255
 mask=Image.new('L',(ref.shape[1],ref.shape[0]));ImageDraw.Draw(mask).polygon(poly,fill=1);m=np.asarray(mask)>0
 r={'localReserve':i,'regionPolygon':poly,'pixels':int(m.sum()),'variants':{}}
 for lab,f in [('prior-native-stone',P/f'reserve{i}-candidate.png'),('recessed-stair',O/f'reserve{i}-stair-candidate.png')]:
  c=np.asarray(Image.open(f).convert('RGB'),float)/255
  r['variants'][lab]={'rawCavityMAE':float(np.abs(c-ref)[m].mean()),'broad5pxCavityMAE':float(np.abs(gaussian_filter(c,(5,5,0))-gaussian_filter(ref,(5,5,0)))[m].mean()),'wholeFrameMAE':float(np.abs(c-ref).mean())}
 rows.append(r)
report={'limits':'Local source69/70 excluded from new stair geometry fit. Source-visible cavity mask manually marked on the real photos, not a calibrated photometric geometry benchmark; lighting, crowd, masonry and rail differences remain. Major structure visually present; source terminal coping remains inaccurate.','rows':rows}
(O/'stair-source-eval-public.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

"""Fixed CP867 cavity benchmark plus separate local floor/terminal regions, inspect images before promotion."""
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
import numpy as np,json
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-upper-paving-material-1735';P=J/'signal-recessed-stair-render-1742';O=J/'signal-terminal-refinement-render-1746'
# Actual script path is defined by renderer output folder, find by report name (one only).
matches=list(J.glob('*/terminal-render-public.json'));assert len(matches)==1;O=matches[0].parent
prior=json.load(open(P/'stair-source-eval-public.json'));rep={'limits':'Same local independent reserve 69/70 and frozen cavity polygons as CP867. Source-specific illumination/crowds differ; not whole scene realism.','rows':[]}
o=Image.new('RGB',(1800,710));draw=ImageDraw.Draw(o)
for j,row in enumerate(prior['rows']):
 i=row['localReserve'];refim=Image.open(A/f'reserve{i}-actual-stone-photo-private.jpg').convert('RGB');ref=np.asarray(refim,float)/255
 mask=Image.new('L',refim.size);ImageDraw.Draw(mask).polygon([tuple(a) for a in row['regionPolygon']],fill=1);m=np.asarray(mask)>0
 r={'localReserve':i,'regionPolygon':row['regionPolygon'],'pixels':int(m.sum()),'variants':{}}
 for k,(lab,im) in enumerate([('source',refim),('CP867',Image.open(P/f'reserve{i}-stair-candidate.png').convert('RGB')),('material-only',Image.open(O/f'reserve{i}-floor-rail-only.png').convert('RGB')),('terminal-geometry',Image.open(O/f'reserve{i}-terminal-geometry.png').convert('RGB'))]):
  o.paste(im.resize((450,325)),(k*450,j*355+30));draw.text((k*450+12,j*355+9),f'Reserve {i}: {lab}',fill='white')
  if k:
   c=np.asarray(im,float)/255;r['variants'][lab]={'rawCavityMAE':float(np.abs(c-ref)[m].mean()),'broad5pxCavityMAE':float(np.abs(gaussian_filter(c,(5,5,0))-gaussian_filter(ref,(5,5,0)))[m].mean()),'wholeFrameMAE':float(np.abs(c-ref).mean())}
 rep['rows'].append(r)
(O/'terminal-evaluation-public.json').write_text(json.dumps(rep,indent=2));o.save(O/'terminal-comparison-private.jpg',quality=94);print(json.dumps(rep,indent=2))

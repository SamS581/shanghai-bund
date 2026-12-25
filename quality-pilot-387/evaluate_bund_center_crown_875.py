"""Compare actual independent views in source-declared fixed tower
region (includes surrounding sky to penalize wrong generic blocks)."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
d=Path('quality-pilot-387/bund-center-875-actual')
regions={194:(245,210,388,459),265:(245,210,390,435)};crown={194:(265,222,373,293),265:(265,219,373,285)}
grid=Image.new('RGB',(1920,1380),(15,15,15));g=ImageDraw.Draw(grid);rep=[]
for j,z in enumerate([194,265]):
 A=[]
 for i,(label,name) in enumerate([('Whole-photograph holdout',f'reference-{z}-private.png'),('Generic mapped block',f'{z}-base-dusk-oidn.png'),('Physical Bund Center',f'{z}-new-dusk-oidn.png')]):
  im=Image.open(d/name).convert('RGB');grid.paste(im,(i*640,j*690));g.text((i*640+6,j*690+646),f'{z}m {label}',fill='white')
  A.append(np.asarray(im).astype('f4')/255)
 row={'station':z}
 for label,box in [('tower',regions[z]),('crown',crown[z])]:
  x0,y0,x1,y1=box;b=np.abs(A[1]-A[0])[y0:y1,x0:x1].mean();n=np.abs(A[2]-A[0])[y0:y1,x0:x1].mean();row[label]={'baseMAE':float(b),'newMAE':float(n),'reductionPct':float(100*(1-n/b))}
 rep.append(row)
grid.save(d/'comparison-proof.jpg',quality=95);(d/'evaluation-public.json').write_text(json.dumps({'rows':rep,'limits':'Fixed source silhouette+sky rectangles; actual independent heldout photos; no claim of exact hidden structure or perfect appearance.'},indent=2));print(rep)

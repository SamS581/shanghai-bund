"""Independent fixed source masks before integrated candidate render.
Compare to previous solid crown directly; separate neighboring roof and
main tower color regions."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'south-context-towers-922-actual';prior=p/'bund-center-875-actual';grid=Image.new('RGB',(1920,1380),'#111111');g=ImageDraw.Draw(grid);rows=[]
regions={194:{'waldorf':(0,301,130,440),'union':(0,255,50,340)},265:{'waldorf':(48,275,214,398),'union':(0,228,88,370)}}
for j,z in enumerate([194,265]):
 A=[]
 for i,(label,file) in enumerate([('Independent photo',prior/f'reference-{z}-private.png'),('Previously selected physical skyline',p/'bund-center-native-888-actual'/f'{z}-native-dusk-oidn.png'),('Waldorf + Union physical context',d/f'{z}-context-dusk-oidn.png')]):
  im=Image.open(file).convert('RGB');grid.paste(im,(i*640,j*690));g.text((i*640+6,j*690+646),f'{z}m {label}',fill='white');A.append(np.asarray(im).astype('f4')/255)
 row={'station':z}
 for label,(x0,y0,x1,y1) in regions[z].items():
  b=np.abs(A[1]-A[0])[y0:y1,x0:x1].mean();n=np.abs(A[2]-A[0])[y0:y1,x0:x1].mean();row[label]={'baseMAE':float(b),'newMAE':float(n),'reductionPct':float(100*(1-n/b))}
 rows.append(row)
grid.save(d/'comparison-proof.jpg',quality=95);(d/'evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual matched whole-photo heldouts and fixed source rectangles, not exact hidden geometry or general photorealism.'},indent=2));print(rows)

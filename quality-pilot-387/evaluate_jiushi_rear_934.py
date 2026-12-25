from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
p=Path('quality-pilot-387');b=p/'hsbc-south-flank-907-actual';d=p/'jiushi-rear-934-actual'
# Predeclared ROIs include source building and sky boundary. Compare as a
# fixed rectangle to penalize any excessive silhouette, not just overlap.
rect={247:(170,101,342,254),282:(0,103,257,271)}
grid=Image.new('RGB',(1920,1380),'#141414');g=ImageDraw.Draw(grid);rows=[]
for j,z in enumerate([247,282]):
 A=[]
 for i,(title,f) in enumerate([('Independent photograph',b/f'reference-{z}-private.png'),('Previously selected physical scene',b/f'{z}-new-dusk-oidn.png'),('Reconstructed Jiushi rear building',d/f'{z}-new-dusk-oidn.png')]):
  im=Image.open(f).convert('RGB');grid.paste(im,(i*640,j*690));g.text((i*640+8,j*690+647),f'{z}m {title}',fill='white');A.append(np.asarray(im,dtype='f4')/255.)
 err0=np.abs(A[0]-A[1]);err1=np.abs(A[0]-A[2]);x0,y0,x1,y1=rect[z]
 a=err0[y0:y1,x0:x1];c=err1[y0:y1,x0:x1]
 sem=np.asarray(Image.open(b/f'labels-{z}-private.png'));mask=np.isin(sem[y0:y1,x0:x1],[2,6,7])
 rows.append({'station':z,'fixedRegionReductionPct':float(100*(1-c.mean()/a.mean())),'buildingRegionReductionPct':float(100*(1-c[mask].mean()/a[mask].mean())),'oldFixedRegionMAE':float(a.mean()),'newFixedRegionMAE':float(c.mean()),'wholeReductionPct':float(100*(1-err1.mean()/err0.mean()))})
grid.save(d/'comparison-proof.jpg',quality=95);(d/'evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual independent 640px dusk renders; fixed source context rectangles including roof silhouette/sky. No broader realism claim.'},indent=2));print(rows)

from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
p=Path('quality-pilot-387');b=p/'hsbc-south-flank-907-actual';d=p/'hsbc-corner-927-actual'
# Fixed source architectural mask from 907, plus fixed narrow corner rectangle.
rect={247:(338,127,380,510),282:(359,157,398,467)}
grid=Image.new('RGB',(1920,1380),'#141414');g=ImageDraw.Draw(grid);rows=[]
for j,z in enumerate([247,282]):
 A=[]
 for i,(title,f) in enumerate([('Independent photograph',b/f'reference-{z}-private.png'),('Selected HSBC flank',b/f'{z}-new-dusk-oidn.png'),('Native stone corner',d/f'{z}-new-dusk-oidn.png')]):
  im=Image.open(f).convert('RGB');grid.paste(im,(i*640,j*690));g.text((i*640+8,j*690+647),f'{z}m {title}',fill='white');A.append(np.asarray(im,dtype='f4')/255.)
 err0=np.abs(A[0]-A[1]);err1=np.abs(A[0]-A[2]);x0,y0,x1,y1=rect[z]
 sem=np.asarray(Image.open(b/f'labels-{z}-private.png'));mask=np.zeros(sem.shape,bool);mask[y0:y1,x0:x1]=True;mask&=np.isin(sem,[2,6,7])
 fixed=Image.open(b/f'mask-{z}-private.png');m=np.asarray(fixed)>0
 rows.append({'station':z,'cornerPixels':int(mask.sum()),'cornerReductionPct':float(100*(1-err1[mask].mean()/err0[mask].mean())),'oldCornerMAE':float(err0[mask].mean()),'newCornerMAE':float(err1[mask].mean()),'originalFlankReductionPct':float(100*(1-err1[m].mean()/err0[m].mean())),'wholeReductionPct':float(100*(1-err1.mean()/err0.mean()))})
grid.save(d/'comparison-proof.jpg',quality=95);(d/'evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual independent 640px dusk renders. Fixed source corner masks from predeclared pixel rectangles and semantic building support. No claims beyond the two views.'},indent=2));print(rows)

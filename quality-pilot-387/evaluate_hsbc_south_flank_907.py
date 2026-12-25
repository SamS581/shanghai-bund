"""Predeclared source-only fixed building masks and separate crown/roof sky
rectangle. Actual old/new compares on two whole-photo held-out sources."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.ndimage import binary_erosion
d=Path('quality-pilot-387/hsbc-south-flank-907-actual')
poly={247:[(196,290),(340,178),(338,407),(204,413)],282:[(139,262),(376,184),(376,415),(272,412),(268,323),(141,286)]}
roof={247:(195,173,335,290),282:(142,180,377,270)}
grid=Image.new('RGB',(1920,1380),'#111111');g=ImageDraw.Draw(grid);rows=[]
for j,z in enumerate([247,282]):
 R=np.array(Image.open(d/f'reference-{z}-private.png').convert('RGB')).astype('f4')/255;im=Image.new('L',(640,640));ImageDraw.Draw(im).polygon(poly[z],fill=255);m=binary_erosion(np.array(im)>0,iterations=3);sem=np.asarray(Image.open(d/f'labels-{z}-private.png'));m&=np.isin(sem,[2,6,7]);Image.fromarray(m.astype('u1')*255).save(d/f'mask-{z}-private.png')
 A=[]
 for i,(label,name) in enumerate([('Independent photo',f'reference-{z}-private.png'),('Previous geometry',f'{z}-base-dusk-oidn.png'),('Measured physical facade',f'{z}-new-dusk-oidn.png')]):
  im=Image.open(d/name).convert('RGB');grid.paste(im,(i*640,j*690));g.text((i*640+8,j*690+647),f'{z}m {label}',fill='white');A.append(np.asarray(im).astype('f4')/255)
 b=np.abs(A[1]-R);n=np.abs(A[2]-R);x0,y0,x1,y1=roof[z];rb=b[y0:y1,x0:x1].mean();rn=n[y0:y1,x0:x1].mean()
 rows.append({'station':z,'facadePixels':int(m.sum()),'baseFacadeMAE':float(b[m].mean()),'newFacadeMAE':float(n[m].mean()),'facadeReductionPct':float(100*(1-n[m].mean()/b[m].mean())),'roofRegionReductionPct':float(100*(1-rn/rb)),'baseWholeMAE':float(b.mean()),'newWholeMAE':float(n.mean())})
grid.save(d/'comparison-proof.jpg',quality=95);(d/'evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual independent whole-photo dusk renders; masks fixed from source before render. Roof rectangle includes sky. Photometric metric is not full realism proof. Eye day/night separate geometry checks.'},indent=2));print(rows)

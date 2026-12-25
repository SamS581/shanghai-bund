"""Compare actual output against two whole-photo independent sources.
Frozen facade masks drawn in reference only before seeing candidate."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion
d=Path('quality-pilot-387/south-red-verandas-870-actual')
poly={247:[(161,282),(199,261),(235,250),(390,249),(432,264),(449,280),(448,412),(161,421)],229:[(164,275),(203,253),(232,247),(392,247),(433,254),(455,269),(450,418),(164,420)]}
grid=Image.new('RGB',(1920,1380),(15,15,15));g=ImageDraw.Draw(grid);rep=[]
for j,z in enumerate([247,229]):
 R=np.asarray(Image.open(d/f'reference-{z}-private.png').convert('RGB')).astype('f4')/255
 mask=Image.new('L',(640,640));ImageDraw.Draw(mask).polygon(poly[z],fill=255);m=binary_erosion(np.array(mask)>0,iterations=3)
 sem=np.asarray(Image.open(d/f'labels-{z}-private.png'));m&=np.isin(sem,[2,6,7])
 Image.fromarray(m.astype('u1')*255).save(d/f'mask-{z}-private.png')
 A=[]
 for i,(label,name) in enumerate([('Whole-photograph holdout',f'reference-{z}-private.png'),('Prior physical scene',f'{z}-base-dusk-oidn.png'),('New solid veranda facade',f'{z}-new-dusk-oidn.png')]):
  im=Image.open(d/name).convert('RGB');grid.paste(im,(i*640,j*690));g.text((i*640+6,j*690+646),f'{z}m {label}',fill='white')
  A.append(np.asarray(im).astype('f4')/255)
 b=np.abs(A[1]-R);n=np.abs(A[2]-R);row={'station':z,'fixedFacadePixels':int(m.sum()),'baseFacadeMAE':float(b[m].mean()),'newFacadeMAE':float(n[m].mean()),'baseWholeMAE':float(b.mean()),'newWholeMAE':float(n.mean())};row['reductionPct']=100*(1-row['newFacadeMAE']/row['baseFacadeMAE']);rep.append(row)
grid.save(d/'comparison-proof.jpg',quality=95)
(d/'evaluation-public.json').write_text(json.dumps({'rows':rep,'limits':'Actual independent whole-photo dusk view; color error affected by captured changing lighting; geometry and day eye visual quality must be checked; not a general photorealism score.'},indent=2));print(rep)

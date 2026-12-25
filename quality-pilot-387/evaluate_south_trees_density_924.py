"""Fixed source masks include lower-plaza foliage/open pavement region,
not crowds or whole frame photoreal proof. Two independent viewpoints."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'south-plaza-trees-924-actual';old=p/'south-plaza-trees-882-actual';prior=p/'south-plaza-installation-861-actual'
grid=Image.new('RGB',(1920,1380),(15,15,15));g=ImageDraw.Draw(grid);rep=[]
polys={194:[(0,274),(640,281),(640,387),(0,383)],229:[(0,302),(640,296),(640,343),(0,401)]}
for j,z in enumerate([194,229]):
 src=prior/'holdout-reference-private.png' if z==194 else old/'reference-229-private.png';base=prior/'holdout-physical-oidn.png' if z==194 else old/'229-base-dusk-oidn.png';new=d/f'{z}-new-dusk-oidn.png';A=[]
 mask=Image.new('L',(640,640));ImageDraw.Draw(mask).polygon(polys[z],fill=255);m=np.asarray(mask)>0
 for i,(label,file) in enumerate([('Independent photograph',src),('Earlier generic tree rows',base),('Voxel-guided dense tree candidate',new)]):
  im=Image.open(file).convert('RGB');grid.paste(im,(i*640,j*690));g.text((i*640+6,j*690+646),f'{z}m {label}',fill='white');A.append(np.asarray(im).astype('f4')/255)
 b=np.abs(A[1]-A[0]);n=np.abs(A[2]-A[0]);rep.append({'station':z,'fixedRegionPixels':int(m.sum()),'baseMAE':float(b[m].mean()),'newMAE':float(n[m].mean()),'reductionPct':float(100*(1-n[m].mean()/b[m].mean()))})
grid.save(d/'comparison-proof.jpg',quality=95);(d/'evaluation-public.json').write_text(json.dumps({'rows':rep,'limits':'Independent source fixed broad plaza polygon includes dynamic elements and illumination; compare visual outline as well, no claim of exact material/vegetation reconstruction. At 194m earlier 18 samples vs candidate 16; minor denoiser variation possible.'},indent=2));print(rep)

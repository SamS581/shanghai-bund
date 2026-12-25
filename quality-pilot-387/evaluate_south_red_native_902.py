"""Repeat the original fixed source mask, compare to original textured
geometry and first failed physical variant. No masks adjusted after test."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
p=Path('quality-pilot-387');prior=p/'south-red-verandas-870-actual';d=p/'south-red-native-902-actual';grid=Image.new('RGB',(2560,1380),'#111111');g=ImageDraw.Draw(grid);rows=[]
for j,z in enumerate([247,229]):
 src=np.array(Image.open(prior/f'reference-{z}-private.png').convert('RGB')).astype('f4')/255;m=np.array(Image.open(prior/f'mask-{z}-private.png'))>0
 A=[]
 for i,(label,path) in enumerate([('Independent photograph',prior/f'reference-{z}-private.png'),('Original physical',prior/f'{z}-base-dusk-oidn.png'),('Rejected all-lit candidate',prior/f'{z}-new-dusk-oidn.png'),('Selective light/native roof candidate',d/f'{z}-native-dusk-oidn.png')]):
  im=Image.open(path).convert('RGB');grid.paste(im,(i*640,j*690));g.text((i*640+8,j*690+647),f'{z}m {label}',fill='white');A.append(np.asarray(im).astype('f4')/255)
 vals=[float(np.abs(a-src)[m].mean()) for a in A[1:]];rows.append({'station':z,'maskPixels':int(m.sum()),'baseMAE':vals[0],'rejectedMAE':vals[1],'newMAE':vals[2],'reductionVsOriginalPct':100*(1-vals[2]/vals[0]),'reductionVsRejectedPct':100*(1-vals[2]/vals[1])})
grid.save(d/'comparison-proof.jpg',quality=95);(d/'evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Repeated true source holdouts using prior frozen masks. Color similarity is not a complete realism criterion. Candidate improvement must beat original before selection.'},indent=2));print(rows)

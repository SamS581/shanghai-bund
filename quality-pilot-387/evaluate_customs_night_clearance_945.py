"""Fixed source polygons chosen before rendering; historical night colors
may differ from modern night. Metrics here are not absolute photometry."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion
p=Path('quality-pilot-387');d=p/'customs-night-flanks-945-actual';s=p/'customs-night-flank-909';Q=json.load(open(s/'camera-944-private.json'));W,H=768,512
polys={
'north-reserve':{'front':[(304,815),(602,739),(596,998),(304,998)],'side':[(607,738),(705,750),(705,996),(601,996)]},
'south-reserve':{'front':[(1060,714),(1260,758),(1259,909),(1054,904)],'side':[(1002,718),(1055,708),(1049,906),(1009,903)]}}
grid=Image.new('RGB',(3*W,2*(H+40)),'#222222');dr=ImageDraw.Draw(grid);rows=[]
for j,key in enumerate(polys):
 ref=Image.open(s/Q[key]['file']).convert('RGB').resize((W,H),Image.Resampling.LANCZOS);images=[ref,Image.open(d/(key+'-base-oidn.png')).convert('RGB'),Image.open(d/(key+'-new-oidn.png')).convert('RGB')];A=[np.array(im).astype('f4')/255 for im in images]
 for i,im in enumerate(images):grid.paste(im,(i*W,j*(H+40)));dr.text((i*W+8,j*(H+40)+H+8),key+' '+['Independent historical night photo','Earlier physical render','High-detail partial facade candidate'][i],fill='white')
 row={'case':key};err=[np.abs(a-A[0]) for a in A[1:]]
 for group,poly in polys[key].items():
  mask=Image.new('L',(W,H));ImageDraw.Draw(mask).polygon([(x*W/1500,y*H/1000) for x,y in poly],fill=255);m=binary_erosion(np.asarray(mask)>0,iterations=1);Image.fromarray(m.astype('u1')*255).save(d/(key+'-'+group+'-mask.png'));e=[float(a[m].mean()) for a in err];row[group]={'pixels':int(m.sum()),'baseMAE':e[0],'newMAE':e[1],'reductionPct':100*(1-e[1]/e[0])}
 rows.append(row)
grid.save(d/'comparison-proof.jpg',quality=94);(d/'evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'2014 actual held-out independent old illumination. Approximate camera validated with reserved geometry controls. Modern east color is intentionally different from historical source. Pixel error insufficient for scene-wide realism; visual side geometry and cropping inspect.'},indent=2));print(rows)

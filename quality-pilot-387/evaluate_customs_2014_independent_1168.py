"""Fixed independent 2014 north comparison, approximate calibration from
944. 2025 night texture uses different exposure/light state, so only
descriptive pixel errors and visual comparison, not exact photometry."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion
p=Path('quality-pilot-387');d=p/'customs-cc0-night-1165/independent-2014-actual';s=p/'customs-night-flank-909';q=json.load(open(s/'camera-944-private.json'))['north-reserve'];W,H=768,512
poly={'front':[(304,815),(602,739),(596,998),(304,998)],'side':[(607,738),(705,750),(705,996),(601,996)]}
ref=Image.open(s/q['file']).convert('RGB').resize((W,H),Image.Resampling.LANCZOS);a=[np.array(ref,dtype='f4')/255];ims=[ref]
for k in ['base','new']:
 im=Image.open(d/k/'reserve-oidn.png').convert('RGB');ims.append(im);a.append(np.array(im,dtype='f4')/255)
grid=Image.new('RGB',(3*W,H+28),'#222');dr=ImageDraw.Draw(grid)
for i,im in enumerate(ims):grid.paste(im,(i*W,0));dr.text((i*W+4,H+4),['2014 whole-photo reserve','prior physical scene','new actual 2025 facade candidate'][i],fill='white')
rows={}
for k,pts in poly.items():
 mask=Image.new('L',(W,H));ImageDraw.Draw(mask).polygon([(x*W/1500,y*H/1000) for x,y in pts],fill=255);m=binary_erosion(np.asarray(mask)>0,iterations=1);errs=[float(np.abs(v[m]-a[0][m]).mean()) for v in a[1:]];rows[k]={'pixels':int(m.sum()),'baseMAE':errs[0],'candidateMAE':errs[1],'changePercent':100*(1-errs[1]/errs[0])}
grid.save(d/'comparison-1168-private.jpg',quality=94);rep={'regions':rows,'limits':'Independent whole-photo 2014 CC0 reserve; 2025 calibration used different source. Historical exposure and night light changes affect errors, visual structure and walking views required.'};(d/'evaluation-1168-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))

from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
p=Path('quality-pilot-387');d=p/'west-far-pyramids-943-actual';case={247:('hsbc-south-flank-907-actual',(50,180,190,310)),265:('telegraph-facade-901-actual',(578,227,640,306))}
out=Image.new('RGB',(1920,1380),'#222');g=ImageDraw.Draw(out);rows=[]
for j,(k,(folder,rect)) in enumerate(case.items()):
 b=p/folder;I=[]
 for i,(label,f) in enumerate([('Independent capture',b/f'reference-{k}-private.png'),('Previous selected scene',b/f'{k}-new-dusk-oidn.png'),('New real-position pyramid buildings',d/f'{k}-new-dusk-oidn.png')]):
  im=Image.open(f).convert('RGB');out.paste(im,(i*640,j*690));g.text((i*640+5,j*690+647),f'{k}m {label}',fill='white');I.append(np.asarray(im,dtype='f4')/255)
 a=np.abs(I[1]-I[0]);c=np.abs(I[2]-I[0]);x0,y0,x1,y1=rect;aa=a[y0:y1,x0:x1];cc=c[y0:y1,x0:x1]
 rows.append({'station':k,'fixedSkylineRegionReductionPct':float(100*(1-cc.mean()/aa.mean())),'oldROI':float(aa.mean()),'newROI':float(cc.mean()),'wholeReductionPct':float(100*(1-c.mean()/a.mean()))})
out.save(d/'comparison-proof.jpg',quality=94);(d/'evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual independent 640px dusk images; fixed reference silhouette rectangles include sky/occluders. Different baseline scene at each station; matched candidate preserves it.'},indent=2));print(rows)

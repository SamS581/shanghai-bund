"""Same actual public native appearance crop; compare initial physical
baseline, selected lamp/neutral stone candidate, refined access panel and
neutral-cap/side material. Candidate foreground geometry still optional."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104/near-lamp-stone-1320');d=p/'actual-1331';r=p/'actual-refs-1323';b=p/'actual-1323';rows=[];proof=Image.new('RGB',(1400,1000),'#222');dr=ImageDraw.Draw(proof)
for i,q in enumerate(json.load(open(r/'refs-private.json'))):
 k=q['case'];fs=[r/q['reference'],b/(k+'-base-oidn.png'),b/(k+'-lowered-oidn.png'),d/(k+'-refined-oidn.png')]
 if not all(f.exists() for f in fs):continue
 ims=[Image.open(f).convert('RGB') for f in fs];W,H=ims[0].size;assert all(abs(x.width-W)<=1 and abs(x.height-H)<=1 for x in ims);w=min(im.width for im in ims);h=min(im.height for im in ims);I=[np.array(im.crop((0,0,w,h)),'f4')/255 for im in ims];row={'case':k,'regions':{}}
 for n in ['head','pier']:
  M=np.asarray(Image.open(r/(k+'-'+n+'-mask.png')))[:h,:w]>0;row['regions'][n]={'pixels':int(M.sum()),'MAE':{v:float(abs(a[M]-I[0][M]).mean())for v,a in zip(['base','lowered','refined'],I[1:])}}
 for j,im in enumerate(ims):
  im.thumbnail((340,400));proof.paste(im,(350*j,420*i));dr.text((350*j+3,420*i+400),k+' '+['native reserve','initial actual','initial lower test','refined physical'][j],fill='white')
 rows.append(row);print(row,flush=True)
proof.save(d/'comparison-1331-private.jpg',quality=94);(d/'evaluation-1331-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual native camera crops. Initial lowered is a reference comparator, not automatically selected. Refined current head style must be documented separately. Source panel proportions measured from training only.'},indent=2))

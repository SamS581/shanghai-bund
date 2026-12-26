from PIL import Image,ImageDraw
from pathlib import Path
import json,numpy as np
p=Path('quality-pilot-387/assets/hsrd-1438/actual-lod-1443');D=json.load(open(p/'report-1443-public.json'))['rows'];cases=sorted({(q['poseId'],q['heading'])for q in D});rows=[]
for id,h in cases:
 a,b=[np.asarray(Image.open(p/(id+'-'+h+'-'+v+'.png')).convert('RGB'),'f4')/255 for v in ('lod2','lod1')];rows.append({'poseId':id,'heading':h,'actual':True,'meanPixelAbsChange':float(abs(a-b).mean())})
# labeled actual matched same-pose pairs; no generated concept image
for k in range(0,len(cases),4):
 C=cases[k:k+4];proof=Image.new('RGB',(4*340,2*434),'#222');g=ImageDraw.Draw(proof)
 for i,(id,h) in enumerate(C):
  for j,lod in enumerate(('lod2','lod1')):
   a=Image.open(p/(id+'-'+h+'-'+lod+'.png')).convert('RGB');a.thumbnail((340,408));x=(i%2*2+j)*340;y=(i//2)*434;proof.paste(a,(x,y));g.text((x+4,y+411),f'{id} {h} {lod.upper()} actual',fill='white')
 proof.save(p/f'paired-preview-{k//4+1:02d}-private.jpg',quality=94)
(p/'paired-evaluation-1443-public.json').write_text(json.dumps({'pairs':rows,'limits':'Actual isolated physical paired scan images. Pixel change quantifies same-camera representation difference, not ground truth image error. Inspect visual detail; actual Bund walking views required.'},indent=2));print(rows)
for pattern,name in [('*-clothing-*.png','clothing'),('*-orientation-*.png','orientation')]:
 files=sorted(p.glob(pattern))
 if not files:continue
 proof=Image.new('RGB',(4*280,((len(files)+3)//4)*355),'#222');g=ImageDraw.Draw(proof)
 for i,f in enumerate(files):
  a=Image.open(f).convert('RGB');a.thumbnail((280,330));x=i%4*280;y=i//4*355;proof.paste(a,(x,y));g.text((x+3,y+332),f.stem[:42],fill='white')
 proof.save(p/f'{name}-actual-preview-1443-private.jpg',quality=94)

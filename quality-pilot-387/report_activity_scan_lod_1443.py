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

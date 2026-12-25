"""Actual independent tree-occluded view: compare only the predeclared
reference foliage region and full frame. Separate optional candidate from
architecture tests; an isolated canopy is not proof of route realism."""
import numpy as np,json,cv2
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path('quality-pilot-387/trade-union-holdouts-695');key='trade-69.4'
# The reference foliage physically hides the Trade Union building.
poly=np.array([(100,241),(131,194),(159,187),(166,163),(203,160),(228,148),(256,150),(278,153),(300,163),(322,155),(351,179),(367,185),(385,218),(395,260),(405,305),(397,346),(375,368),(359,390),(327,419),(278,425),(227,408),(191,383),(155,358),(130,329),(113,285)],'i4')
mask=np.zeros((512,512),'u1');cv2.fillPoly(mask,[poly],255);mask=cv2.erode(mask,np.ones((5,5),'u1'))>0;Image.fromarray(mask.astype('u1')*255).save(p/(key+'-foliage-mask.png'))
refs=[p/(key+'-ref.png'),p/'candidate'/(key+'-oidn.png'),p/'canopy706'/(key+'-oidn.png')];im=[np.asarray(Image.open(f).convert('RGB'),dtype='f4')/255 for f in refs];row={'case':key,'actual':True,'metrics':{}}
for name,a in [('full',np.ones((512,512),bool)),('referenceFoliage',mask)]:
 x,y=[float(np.mean(abs(v[a]-im[0][a]))) for v in im[1:]];row['metrics'][name]={'pixels':int(a.sum()),'beforeMAE':x,'afterMAE':y,'relativeImprovementPercent':100*(x-y)/x}
out=Image.new('RGB',(1536,542),'#222');d=ImageDraw.Draw(out);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
for j,(f,label) in enumerate(zip(refs,['Independent reference','Earlier physical canopy','Additional measured foliage positions'])):out.paste(Image.open(f).convert('RGB'),(j*512,30));d.text((j*512+7,5),label,font=font,fill='white')
(p/'canopy723-evaluation-public.json').write_text(json.dumps(row,indent=2));out.save(p/'canopy723-comparison-private.jpg',quality=92);print(row)

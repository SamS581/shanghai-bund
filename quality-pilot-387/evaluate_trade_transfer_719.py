"""Compare actual inferred-color-transfer trial to 700 physical body on
unchanged independent reference-only masks. Retain original if not better."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path('quality-pilot-387/trade-union-holdouts-695');rows=[];W=512;H=542;out=Image.new('RGB',(W*3,H*2),'#202020');draw=ImageDraw.Draw(out);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
for i,k in enumerate(['trade-20.3','trade-49.8']):
 refs=[p/(k+'-ref.png'),p/'candidate'/(k+'-oidn.png'),p/'transfer713'/(k+'-oidn.png')];im=[np.asarray(Image.open(f).convert('RGB'),dtype='f4')/255 for f in refs]
 mask={'full':np.ones((512,512),bool),'visibleFacade':np.asarray(Image.open(p/(k+'-visible-mask.png')))>0,'visibleCrown':np.asarray(Image.open(p/(k+'-crown-mask.png')))>0,'fixedProjected':np.asarray(Image.open(p/(k+'-roi.png')))>0}
 row={'case':k,'actual':True,'metrics':{}}
 for label,a in mask.items():
  x,y=[float(np.mean(abs(v[a]-im[0][a]))) for v in im[1:]];row['metrics'][label]={'beforeMAE':x,'afterMAE':y,'relativeImprovementPercent':100*(x-y)/x}
 rows.append(row)
 for j,(f,label) in enumerate(zip(refs,['Independent reference','700 measured body','713 source-calibrated gaps'])):
  x=j*W;y=i*H;out.paste(Image.open(f).convert('RGB'),(x,y+27));draw.text((x+8,y+4),f'{k} | {label}',font=font,fill='white')
(p/'transfer719-evaluation-public.json').write_text(json.dumps(rows,indent=2));out.save(p/'transfer719-comparison-private.jpg',quality=92);print(json.dumps(rows,indent=2))

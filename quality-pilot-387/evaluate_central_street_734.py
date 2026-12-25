"""Actual withheld street-context comparisons. The simulated vehicles do not
represent the same moment, so full road-region RGB error is descriptive only;
it does not measure exact dynamic reconstruction. Fixed reference-only masks
defined before inspecting any candidate output."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path('quality-pilot-387/white-facade-holdouts-716')
# Visible street scene regions, including moving traffic and street
# vegetation; separate static exposed pavement patches where possible.
regions={'white-29.97': [(0,352),(511,360),(511,423),(0,417)],
         'white-49.75':[(0,344),(511,346),(511,425),(0,425)]}
static={
 'white-29.97':[[(24,389),(88,389),(124,396),(114,406),(24,406)],[(352,382),(397,383),(412,394),(355,396)],[(435,394),(502,394),(504,404),(435,408)]],
 'white-49.75':[[(6,375),(47,376),(50,387),(5,390)],[(149,390),(195,387),(206,397),(143,402)],[(405,383),(460,383),(475,396),(419,398)]]}
for k in regions:
 for nm,P in [('streetContext',[regions[k]]),('visibleRoad',static[k])]:
  a=np.zeros((512,512),'u1')
  for q in P:cv2.fillPoly(a,[np.array(q,'i4')],255)
  Image.fromarray(a).save(p/f'{k}-{nm}-734-mask.png')
rows=[];keys=[k for k in regions if (p/'street733'/(k+'-oidn.png')).is_file()];assert keys
W=512;H=542;out=Image.new('RGB',(W*3,H*len(keys)),'#222');d=ImageDraw.Draw(out);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
for i,k in enumerate(keys):
 fs=[p/(k+'-ref.png'),p/'candidate'/(k+'-oidn.png'),p/'street733'/(k+'-oidn.png')];im=[np.asarray(Image.open(f).convert('RGB'),dtype='f4')/255 for f in fs]
 masks={'full':np.ones((512,512),bool),'streetContext':np.asarray(Image.open(p/f'{k}-streetContext-734-mask.png'))>0,'visibleRoad':np.asarray(Image.open(p/f'{k}-visibleRoad-734-mask.png'))>0}
 row={'case':k,'actual':True,'metrics':{}}
 for label,a in masks.items():
  x,y=[float(np.mean(abs(v[a]-im[0][a]))) for v in im[1:]];row['metrics'][label]={'pixels':int(a.sum()),'beforeMAE':x,'afterMAE':y,'relativeImprovementPercent':100*(x-y)/x}
 rows.append(row)
 for j,(f,label) in enumerate(zip(fs,['Independent photograph','Earlier physical context','733 simulated street context'])):
  x=j*W;y=i*H;out.paste(Image.open(f).convert('RGB'),(x,y+27));d.text((x+8,y+4),f'{k} | {label}',font=font,fill='white')
(p/'street734-evaluation-public.json').write_text(json.dumps(rows,indent=2));out.save(p/'street734-actual-comparison-private.jpg',quality=93);print(json.dumps(rows,indent=2))

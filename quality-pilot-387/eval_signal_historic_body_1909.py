"""Fixed independent crop and masonry comparison. A visibly hidden or blank surface is a rejection."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json,sys
from scipy.ndimage import binary_erosion,binary_dilation
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-forward-source-1868';O=J/('signal-south-historic-body-render-1909' if len(sys.argv)==1 else sys.argv[1]);R=[];mont=Image.new('RGB',(1500,3*445),'#222');d=ImageDraw.Draw(mont)
for k,i in enumerate([74,76,80]):
 p=Image.open(A/f'{i}-source-private.png').crop((600,0,1100,420));b=Image.open(O/f'{i}-baseline.png');c=Image.open(O/f'{i}-candidate.png');ref,B,C=[np.asarray(z.convert('RGB'),np.float32)/255 for z in (p,b,c)];eb=np.abs(ref-B);ec=np.abs(ref-C);r,g,bl=ref.transpose(2,0,1);l=ref.mean(2);sat=ref.max(2)-ref.min(2);green=binary_erosion((g>r*.99)&(g>bl*1.15)&(l<.65),iterations=2);ys,xs=np.meshgrid(np.arange(420),np.arange(600,1100),indexing='ij');roi=(xs>=800)&(ys>=155)&(ys<=390);stone=roi&(l>.27)&(l<.8)&(sat<.29)&~binary_dilation(green,iterations=3)&~((bl>r*1.14)&(bl>.57))
 q={'row':i,'wholeMAE':[float(eb.mean()),float(ec.mean())],'masonryMAE':[float(eb[stone].mean()),float(ec[stone].mean())],'masonryPixels':int(stone.sum())}
 for key in ['whole','masonry']:q[key+'ImprovementPct']=100*(1-q[key+'MAE'][1]/q[key+'MAE'][0])
 R.append(q);print(i,q['wholeImprovementPct'],q['masonryImprovementPct'])
 for j,(lab,im) in enumerate([('Independent photo',p),('Before',b),('Candidate',c)]):d.text((j*500+5,k*445+3),f'{i} | {lab}',fill='white');mont.paste(im,(j*500,k*445+23))
(O/'body-eval-public.json').write_text(json.dumps({'limits':'Approximate independent evaluation masks and fixed crop. Visual verification necessary.','results':R},indent=2));mont.save(O/'body-comparison-private.jpg',quality=92)

"""Actual heldout render evaluation on frozen static candidate face masks."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/pier-texture-546-qa');cases=[q for q in json.load(open(p/'cases-private.json')) if q['maskPixels']>500];g=Image.new('RGB',(1536,542*len(cases)),(25,25,25));d=ImageDraw.Draw(g);r=[]
for i,q in enumerate(cases):
 k=q['index'];a,b,c=[np.array(Image.open(p/f'{k}-{v}.png').convert('RGB'))/255. for v in ['reference','baseline','candidate']];m=np.array(Image.open(p/f'{k}-mask.png'))>0
 e0=float(abs(b-a)[m].mean());e1=float(abs(c-a)[m].mean());r.append({'faceIndex':k,'staticMaskPixels':int(m.sum()),'baselineMAE':e0,'candidateMAE':e1,'improvementFraction':(e0-e1)/e0,'actualRenderMeanChange':float(abs(c-b).mean())})
 for j,(im,label) in enumerate([(a,'withheld photo'),(b,'baseline render'),(c,'candidate render')]):g.paste(Image.fromarray(np.uint8(im*255+.5)),(j*512,i*542+30));d.text((j*512+5,i*542+8),f'{k} | {label}',fill='white')
report={'cases':r,'actualRenders':2*len(cases),'allImprove':all(x['improvementFraction']>0 for x in r),'limits':'Fixed static pier patch, not whole scene metric. Unobserved texture blended with prior. Visual inspection and selection separately required.'}
(p/'evaluation-public.json').write_text(json.dumps(report,indent=2));g.save(p/'actual-comparison-private.jpg',quality=94);print(report)

"""Three independent photographed terrace views; fixed measured region, actual OIDN renders."""
import json,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');qa=p/'terrace-565-qa';out=p/'terrace-565-actual';cases=json.load(open(qa/'cases-private.json'));W=640;g=Image.new('RGB',(3*W,(W+28)*len(cases)),(22,22,25));d=ImageDraw.Draw(g);r=[]
for i,q in enumerate(cases):
 label=q['label'];paths=[qa/(label+'-reference.png'),out/(label+'-baseline-oidn.png'),out/(label+'-candidate-oidn.png')]
 if not all(f.is_file() for f in paths):continue
 a,b,c=[np.asarray(Image.open(f).convert('RGB'))/255. for f in paths];m=np.asarray(Image.open(qa/(label+'-mask.png')))>127;e0=float(abs(a-b)[m].mean());e1=float(abs(a-c)[m].mean());r.append({'case':label,'staticMaskPixels':int(m.sum()),'baselineRGBMAE':e0,'candidateRGBMAE':e1,'relativeImprovement':1-e1/e0,'fullFrameChange':float(abs(b-c).mean())})
 for j,(im,t) in enumerate([(a,'heldout'),(b,'prior actual OIDN'),(c,'candidate actual OIDN')]):g.paste(Image.fromarray(np.uint8(im*255+.5)),(j*W,i*(W+28)+28));d.text((j*W+5,i*(W+28)+7),label+' | '+t,fill='white')
rep={'cases':r,'complete':len(r)==len(cases),'limits':'Projected terrace volume with semantic person exclusion; crowds partly occlude stair geometry. Visual inspection, correct stair/wall geometry and translated walking-height clearance required before selection.'};(out/'evaluation-public.json').write_text(json.dumps(rep,indent=2));g.save(out/'actual-comparison-private.jpg',quality=94);print(rep)

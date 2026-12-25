"""Compare actual renders against predeclared whole-photo static masks."""
from pathlib import Path
from PIL import Image,ImageDraw
import json,numpy as np
p=Path('quality-pilot-387');qa=p/'rail-crest-552-qa';actual=p/'rail-crest-552-actual';cases=json.load(open(qa/'cases-private.json'));n=len(cases);W=512;g=Image.new('RGB',(W*3,(W+28)*n),(23,23,24));d=ImageDraw.Draw(g);r=[]
for i,q in enumerate(cases):
 name=q['label'];paths=[qa/(name+'-reference.png'),actual/'baseline'/(name+'.png'),actual/'profile558'/(name+'.png')]
 if not all(f.is_file() for f in paths):continue
 a,b,c=[np.array(Image.open(f).convert('RGB'))/255. for f in paths];m=np.array(Image.open(qa/(name+'-mask.png')))>0
 e0=float(abs(a-b)[m].mean());e1=float(abs(a-c)[m].mean());r.append({'case':name,'maskPixels':int(m.sum()),'baselineMAE':e0,'candidateMAE':e1,'relativeImprovement':(e0-e1)/e0,'actualFullFrameDifference':float(abs(b-c).mean())})
 for j,(im,label) in enumerate([(a,'reference'),(b,'baseline'),(c,'candidate')]):g.paste(Image.fromarray(np.uint8(im*255+.5)),(W*j,i*(W+28)+28));d.text((W*j+5,i*(W+28)+7),name+' | '+label,fill='white')
rep={'cases':r,'complete':len(r)==n,'fixedRegionImprovementCount':sum(x['relativeImprovement']>0 for x in r),'limits':'Actual static rail-region RGB error from independent whole-photo images. Must inspect changed geometry, not select by metric alone.'}
(actual/'profile558-evaluation-public.json').write_text(json.dumps(rep,indent=2));g.save(actual/'profile558-comparison-private.jpg',quality=94);print(rep)

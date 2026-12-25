"""Independent actual denoised render comparison, absolute RGB and small-scale
relative luminance. No texture fit on reserved whole photographs."""
import json,numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');qa=p/'intrinsic-paving-557-qa';base=p/'intrinsic-paving-557-actual';out=p/'native-joints-562-actual';cases=[q for q in json.load(open(qa/'cases-private.json')) if q['maskPixels']>1000 and 'tile-07' in q['label']];W=512;g=Image.new('RGB',(3*W,(W+28)*len(cases)),(22,22,25));d=ImageDraw.Draw(g);r=[]
def hp(x):
 y=np.log(np.maximum(np.mean(x,axis=2),.035));return y-gaussian_filter(y,2.)
for i,q in enumerate(cases):
 label=q['label'];paths=[qa/(label+'-reference.png'),base/(label+'-baseline-oidn.png'),out/(label+'-candidate-oidn.png')]
 if not all(f.is_file() for f in paths):continue
 a,b,c=[np.asarray(Image.open(f).convert('RGB'))/255. for f in paths];m=np.asarray(Image.open(qa/(label+'-mask.png')))>127;e0=float(abs(a-b)[m].mean());e1=float(abs(a-c)[m].mean());h0=float(abs(hp(a)-hp(b))[m].mean());h1=float(abs(hp(a)-hp(c))[m].mean());r.append({'case':label,'staticMaskPixels':int(m.sum()),'baselineRGBMAE':e0,'candidateRGBMAE':e1,'relativeRGBImprovement':1-e1/e0,'baselineDetailMAE':h0,'candidateDetailMAE':h1,'relativeDetailImprovement':1-h1/h0})
 for j,(im,t) in enumerate([(a,'heldout'),(b,'prior actual OIDN'),(c,'candidate actual OIDN')]):g.paste(Image.fromarray(np.uint8(im*255+.5)),(j*W,i*(W+28)+28));d.text((j*W+5,i*(W+28)+7),label+' | '+t,fill='white')
rep={'cases':r,'complete':len(r)==len(cases),'limits':'Static mask fixed in 3D and labels; shadows not fully separable in independent photo. High-pass metric is relative luminance only; select only if visual quality improves and no baked transient artifacts.'}
(out/'evaluation-public.json').write_text(json.dumps(rep,indent=2));g.save(out/'actual-comparison-private.jpg',quality=94);print(rep)

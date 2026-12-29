"""Representative night urban-haze color from two authorized source photos,
with a third held-out photo for appearance check. Not calibrated HDR light,
precise all-sky image or measured night radiometry. No private EXIF read.
"""
import json,sys,numpy as np
from pathlib import Path
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');S=Path('restore/daynight-review');assert len(sys.argv)==4,'Supply two training stems and one reserved source stem';train=tuple(sys.argv[1:3]);reserve=sys.argv[3]
def sample(n):
 im=np.asarray(Image.open(S/(n+'-1800-private.jpg')).convert('RGB')).astype(np.float32)/255.;h,w=im.shape[:2];y,x=np.indices((h,w));Y=y/h;X=x/w;lum=im.mean(-1);neutral=(im.max(-1)-im.min(-1)<.18)&(lum>.04)&(lum<.48)&(X>.03)&(X<.97);out=[]
 for lo,hi in ((.02,.15),(.18,.31),(.34,.45)):
  m=(Y>=lo)&(Y<hi)&neutral;assert m.sum()>100;out.append(dict(encodedMedian=np.median(im[m],axis=0).tolist(),samples=int(m.sum())))
 return out
D=[sample(n)for n in train];V=sample(reserve);C=np.median([[q['encodedMedian']for q in row]for row in D],axis=0);v=np.asarray([q['encodedMedian']for q in V]);out=dict(trainingPhotos=2,reservePhotos=1,trainingSamples=sum(q['samples']for r in D for q in r),medianEncodedTopMidLow=C.tolist(),reserveBandMedianRGBError=np.mean(abs(C-v),axis=1).tolist(),limits='Representative night urban haze color under heterogeneous camera exposure. Gradient angular mapping and lighting estimated, not calibrated HDR, actual all-sky photography or measured irradiance.');(R/'original-corridor-night-representative-sky-color-private.json').write_text(json.dumps(out,indent=2));print(out,flush=True)

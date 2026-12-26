"""Same actual physical scene and camera at ordinary preview vs higher
pixel count/sample count. Compare high-detail crops and downsampled
high-res image to ordinary actual render. No matched source photograph
at translated walking height or claim of photorealism.
"""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'high-resolution-walking-1462-actual';a=Image.open(p/'selected-dusk-1455-actual/plaza-dusk-north-oidn.png').convert('RGB');b=Image.open(d/'plaza-dusk-north-oidn.png').convert('RGB');A=np.asarray(a,'f4')/255;B=np.asarray(b.resize(a.size,Image.Resampling.LANCZOS),'f4')/255
def highpass(x):
 y=x@np.array([.2126,.7152,.0722],'f4');return float(np.std(y-cv2.GaussianBlur(y,(0,0),1.2)))
proof=Image.new('RGB',(1536,1280),'#222');g=ImageDraw.Draw(proof)
for j,(im,lab) in enumerate([(a,'960×640 ordinary actual'),(b,'1536×1024 higher-quality actual')]):
 v=im.copy();v.thumbnail((768,512));proof.paste(v,(768*j,0));g.text((768*j+6,516),lab,fill='white')
# Larger crops at equal displayed scale show real physical leaf/paving
# detail rather than magnifying the selected/high-quality screenshot.
boxes=[(.10,.34,.45,.78),(.52,.24,.90,.60)]
for k,box in enumerate(boxes):
 for j,(im,label) in enumerate([(a,'ordinary preview crop'),(b,'higher pixel/sample crop')]):
  w,h=im.size;crop=im.crop(tuple(int(t*s)for t,s in zip(box,(w,h,w,h))));crop=crop.resize((768,350),Image.Resampling.LANCZOS);proof.paste(crop,(j*768,542+k*369));g.text((j*768+5,895+k*369),label,fill='white')
proof.save(d/'actual-detail-comparison-1462-private.jpg',quality=95)
rep={'sameCamera':True,'previewResolution':list(a.size),'higherResolution':list(b.size),'pixelCountRatio':(b.width*b.height)/(a.width*a.height),'downsampledMeanAbsoluteRGBChange':float(abs(A-B).mean()),'previewHighpassRMS':highpass(A),'higherResolutionDownsampledHighpassRMS':highpass(B),'limits':'Actual physical scene render at higher spatial/ray sampling. Same camera and mode; no source match, not a real-time renderer or final realism assertion.'};(d/'detail-comparison-1462-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)

"""Compare actual raw clear-day variants against representative reserved
source sky color, not same-camera reconstruction error or true radiometry.
All fixed pixels selected as unobstructed sky according to prior actual views.
"""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');S=Path('restore/daynight-review');src=np.asarray(Image.open(S/'IMG_4255-1800-private.jpg').convert('RGB')).astype(np.float32)/255.;h,w=src.shape[:2];y,x=np.indices((h,w));Y=y/h;X=x/w;blue=(src[:,:,2]-src[:,:,0]>.065)&(src[:,:,1]-src[:,:,0]>.025)&(src[:,:,2]-src[:,:,1]>.025)&(src.mean(-1)>.14)&(src.mean(-1)<.84);m=(Y>=.02)&(Y<.16)&(X>.03)&(X<.97)&blue;ref=np.median(src[m],axis=0);assert m.sum()>100
H=['cc1b97b3f8c12d74','5b438abef6ab244d'];out=[];sheet=Image.new('RGB',(960,672),'#222');draw=ImageDraw.Draw(sheet)
for i,heading in enumerate(('east-80','north-140')):
 rec=dict(view=heading,reserveSkyMedian=ref.tolist())
 for j,hash in enumerate(H):
  p=next(R.glob(f'*sixth-day-tour-{heading}*cfg-{hash}-actual-private.png'));im=Image.open(p).convert('RGB');a=np.asarray(im,np.float32)/255;box=a[5:45,100:330] if heading.startswith('east') else a[5:45,300:460];col=np.median(box.reshape(-1,3),axis=0);rec['v'+str(j+1)]=dict(renderSkyMedian=col.tolist(),representativeSkyColorMAE=float(np.mean(abs(col-ref))));im.thumbnail((480,320));sheet.paste(im,(j*480,i*336+16));draw.text((j*480+5,i*336+2),heading+' clear-day '+('v1' if j==0 else 'refined v2'),fill='white')
 out.append(rec);print(rec,flush=True)
(R/'CP1261-clear-day-v2-comparison-private.jpg').parent.mkdir(parents=True,exist_ok=True);sheet.save(R/'CP1261-clear-day-v2-comparison-private.jpg',quality=92);(R/'CP1261-clear-day-sky-check-private.json').write_text(json.dumps(dict(views=out,limits='Representative reserved sky color comparison, not calibrated same-camera pixel accuracy. Raw actual images; source gradient elevation inferred.'),indent=2))

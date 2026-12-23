"""Complete the *appearance* of a local KartaView 2017 wall panel using its
own photographed foliage material for unobserved sections, rather than
overlay a dark 2017 sample on incompatible bright 2019 seasonal planting.
All filled pixels are estimates. © Grab and KartaView Contributors, CC BY-SA 4.0.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('fit',type=Path);p.add_argument('rectified',type=Path);p.add_argument('stepPhoto',type=Path);p.add_argument('output',type=Path);a=p.parse_args();f=json.loads(a.fit.read_text());q=f['rectification']
observed=np.array(Image.open(a.rectified).convert('RGBA'));rgb=observed[:,:,:3].astype(float)/255
# Correct underexposure without inventing photographic detail.
rgb=np.uint8(np.minimum(1,rgb**.63)*255)
# Conservative clean green foliage sample in the supported static mask.
tile=Image.fromarray(rgb).crop((320,42,438,118)).resize((128,96),Image.Resampling.LANCZOS)
tile=np.array(tile)
W,H=768,300;yLo=.14;yHi=4.1
zz,yy=np.meshgrid(np.arange(W),np.arange(H));tx=zz%256;ty=yy%192;tx=np.where(tx<128,tx,255-tx);ty=np.where(ty<96,ty,191-ty)
base=tile[ty,tx].astype(float)
# Lower fascia is gray stone, informed by the actual step/coping photograph.
source=Image.open(a.stepPhoto).convert('RGB');w,h=source.size
stone=np.array(source.crop((int(w*.48),int(h*.795),int(w*.66),int(h*.81))).resize((192,24),Image.Resampling.LANCZOS)).astype(float)
stone=np.minimum(255,stone*1.2);stoneSample=stone[(yy%24),(zz%192)]
worldY=yHi-yy/(H-1)*(yHi-yLo);mix=np.clip((1.0-worldY)/.22,0,1)
base=base*(1-mix[:,:,None])+stoneSample*mix[:,:,None]
top=int(round((yHi-q['yMax'])/(yHi-yLo)*(H-1)));bottom=int(round((yHi-q['yMin'])/(yHi-yLo)*(H-1)))
oc=Image.fromarray(np.dstack([rgb,observed[:,:,3]]),'RGBA').resize((W,bottom-top+1),Image.Resampling.LANCZOS)
oc=np.array(oc);alpha=oc[:,:,3:4]/255;base[top:bottom+1]=oc[:,:,:3]*alpha+base[top:bottom+1]*(1-alpha)
# Only longitudinal edges fade to the historical 2019 floral treatment.
fade=np.minimum(np.clip(zz/44,0,1),np.clip((W-1-zz)/44,0,1))
out=np.dstack([np.uint8(np.clip(base,0,255)),np.uint8(fade*255)])
Image.fromarray(out,'RGBA').save(a.output,quality=86)
print({'width':W,'height':H,'yMin':yLo,'yMax':yHi,'observedPortionOfComposite':q['coverage']*(q['yMax']-q['yMin'])/(yHi-yLo)})

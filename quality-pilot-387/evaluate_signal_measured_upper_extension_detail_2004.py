"""Actual CP1009 vs source-correlated upper-extension material in fixed
local row57 source region. This holdout excluded from new texture fit; not
claimed a globally held-out historic project photo. Compare actual render."""
from pathlib import Path
import cv2,numpy as np,json
from PIL import Image,ImageDraw,ImageFont
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');i=57
source=Image.open(R/f'northern-upper-deck-local-eval{i}-private.jpg').convert('RGB').resize((750,562),Image.Resampling.LANCZOS);src=np.asarray(source,dtype=np.float32)/255;mask=np.asarray(Image.open(R/'northern-upper-deck-local-eval57-fixed-mask-private.png').convert('L'))>0;assert mask.shape==src.shape[:2];rep={'limits':'Actual fixed local source row57, separate from three texture-fitting views, approximate neutral pavement region. No claims of calibrated reflectance or exact relief.','eligiblePixels':int(mask.sum())};ims=[source];sl=src@np.array([.2126,.7152,.0722]);hp=sl-cv2.GaussianBlur(sl,(0,0),1.5)
for tag in ('cp1015prior','cp1015detail'):
 im=Image.open(R/f'northern-upper-deck-local-eval{i}-{tag}-render-private.png').convert('RGB');a=np.asarray(im,dtype=np.float32)/255;assert a.shape==src.shape;l=a@np.array([.2126,.7152,.0722]);p=l-cv2.GaussianBlur(l,(0,0),1.5);rep[tag]={'fixedPavementRGBError':float(abs(a[mask]-src[mask]).mean()),'fixedDetailError':float(abs(p[mask]-hp[mask]).mean()),'medianRGB':np.median(a[mask],axis=0).tolist(),'wholeRGBError':float(abs(a-src).mean())};ims.append(im)
rep['fixedPavementReductionPercent']=100*(1-rep['cp1015detail']['fixedPavementRGBError']/rep['cp1015prior']['fixedPavementRGBError']);print(rep,flush=True);(R/'upper-extension-observed-detail-evaluation-public.json').write_text(json.dumps(rep,indent=2));o=Image.new('RGB',(1500,404),'#20242b');d=ImageDraw.Draw(o);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
for j,(im,lab) in enumerate(zip(ims,('Actual separate reference','Current scene','Observed-stone material trial'))):o.paste(im.resize((500,374),Image.Resampling.LANCZOS),(j*500,30));d.text((j*500+12,6),lab,font=font,fill='white')
o.save(R/'cp1015-upper-extension-proof-private.jpg',quality=94)

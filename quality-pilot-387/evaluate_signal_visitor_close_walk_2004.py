"""Evaluate matched actual close walking renders, not independent reference.
Native texture detail and non-target pixel invariance; cannot prove lifelike identity."""
from pathlib import Path
import numpy as np,cv2,json
from PIL import Image,ImageDraw,ImageFont
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
ims=[np.asarray(Image.open(R/f'northern-visitor-close-walk-{v}-private.png').convert('RGB')).astype(np.float32)/255 for v in ('prior','tiles')];a,b=ims
assert a.shape==b.shape==(600,800,3);mask=np.zeros(a.shape[:2],np.uint8);cv2.fillPoly(mask,[np.array([(404,67),(451,73),(479,110),(480,171),(509,201),(532,366),(525,514),(489,553),(469,600),(305,600),(316,517),(285,362),(305,226),(365,183),(381,115)],np.int32)],1)
# Subregions deliberately exclude noisy background, and measure same-camera detail change only.
rois={'hood_and_face':(393,102,460,198),'jacket':(352,280,474,468),'phone_and_hand':(365,286,438,344),'trousers':(335,550,469,596)}
rep={'limits':'Actual identical 1.65m eye height at 1.55m horizontal distance from existing anonymous licensed scan. Matched rendering comparison only, no independent portrait reference. Native texture detail does not prove lifelike human appearance.','pixelsChanged':int(np.any(a!=b,axis=2).sum()),'targetMeanRGBChange':float(np.abs(a-b)[mask>0].mean()),'outsideMeanRGBChange':float(np.abs(a-b)[mask==0].mean()),'regions':{}}
for k,(x0,y0,x1,y1) in rois.items():
 r=[]
 for i in ims:
  g=cv2.cvtColor(i[y0:y1,x0:x1],cv2.COLOR_RGB2GRAY);h=g-cv2.GaussianBlur(g,(0,0),1);r.append({'highPassRMS':float(np.sqrt(np.mean(h*h))),'meanGradient':float(np.hypot(cv2.Sobel(g,-1,1,0),cv2.Sobel(g,-1,0,1)).mean())})
 rep['regions'][k]={'prior':r[0],'native':r[1],'meanRGBChange':float(np.abs(a[y0:y1,x0:x1]-b[y0:y1,x0:x1]).mean())}
(R/'visitor-native-close-walk-evaluation-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
# Actual render crops side-by-side with labels; no generative enhancement.
canvas=Image.new('RGB',(1040,650),'#20242b');d=ImageDraw.Draw(canvas);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
for j,v in enumerate(('prior','tiles')):
 x=j*520;im=Image.open(R/f'northern-visitor-close-walk-{v}-private.png').convert('RGB');crop=im.crop((200,0,700,600));canvas.paste(crop,(x+10,40));d.text((x+12,10),('512 texture cap (prior)','Native 2K tiles (trial)')[j],font=font,fill='white')
canvas.save(R/'cp1012-visitor-close-walk-proof-private.jpg',quality=94)

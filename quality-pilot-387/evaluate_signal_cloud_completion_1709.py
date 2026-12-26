from PIL import Image,ImageDraw
import numpy as np,json
from pathlib import Path
J=Path('journey-expansion-1493'); A=J/'signal-overcast-sky-1707'; B=J/'signal-overcast-sky-1709'; D=J/'signal-native-day-1706'; N=J/'signal-unified-modes-1708'; oldN=J/'signal-night-coherent-fallback-1701'
def arr(p,size=None):
 i=Image.open(p).convert('RGBA')
 if size:i=i.resize(size,Image.Resampling.LANCZOS)
 return np.asarray(i,dtype=float)/255
def evaluate(source,variants,maskfile=None):
 sz=Image.open(variants[0][1]).size
 ref=arr(source,sz);mask=ref[:,:,3]>.95
 if maskfile:mask&=arr(maskfile,sz)[:,:,3]>.95
 return {'pixels':int(mask.sum()),'MAE':{label:float(np.abs(arr(p,sz)[:,:,:3]-ref[:,:,:3])[mask].mean()) for label,p in variants}}
rep={'source165SkyTraining':evaluate(A/'sky165-source-private.png',[(v,p) for v,p in [('flat',A/'commons165-flat-quality.png'),('partial',A/'commons165-cloud-quality.png'),('completed',B/'commons165-filled-quality.png')]]),'independentDayNorthStaticSkylineOriginalAlpha':evaluate(D/'day-north-color-source-private.png',[('flat',A/'day-north-reserve-flat-quality.png'),('partial',A/'day-north-reserve-cloud-quality.png'),('completed',B/'day-north-reserve-filled-quality.png')]),'independentDayNorthDepthGatedOverlap':evaluate(D/'day-north-color-source-private.png',[('flat',A/'day-north-reserve-flat-quality.png'),('partial',A/'day-north-reserve-cloud-quality.png'),('completed',B/'day-north-reserve-filled-quality.png')],D/'day-north-color-new-gated-private.png'),'limits':'Mask thresholds .95, Lanczos resizing. Sky training not independent; skyline reserves do not validate unseen clouds. Full west and north visual diagnostics.'}
(B/'cloud-plate-eval-public.json').write_text(json.dumps(rep,indent=2))
print(json.dumps(rep,indent=2))
def sheet(items,f,cell=(650,460)):
 w,h=cell;out=Image.new('RGB',(w*2,h*((len(items)+1)//2)),'#161616');d=ImageDraw.Draw(out)
 for i,(p,label) in enumerate(items):
  im=Image.open(p);im.thumbnail((w-12,h-30));x=i%2*w;y=i//2*h;out.paste(im,(x+(w-im.width)//2,y+28));d.text((x+10,y+7),label,fill='white')
 out.save(f,quality=90)
sheet([(oldN/'walk-coherent-quality.png','Previous selected night geometry'),(N/'walk-east-unified-night-quality.png','Unified night geometry'),(N/'walk-translated-unified-night-quality.png','Actual translated viewpoint'),(N/'owner-night-01-unified-night-quality.png','Actual reserved skyline viewpoint')],'/tmp/Bund-CP849-unified-night-proof-private.jpg')
sheet([(A/'walk-east-cloud-quality.png','Partial sky plate - visible edge seams'),(B/'walk-east-filled-quality.png','Completed sky - actual eye-height render'),(B/'walk-translated-filled-quality.png','Translated eye-height render'),(B/'walk-west-full-filled-quality.png','Full scene west - facade work remains'),(B/'walk-north-full-filled-quality.png','Full scene north - distant context incomplete'),(B/'commons165-filled-quality.png','Actual calibrated training-camera render')],'/tmp/Bund-CP850-cloud-completion-proof-private.jpg')

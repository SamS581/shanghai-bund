"""Actual matched-camera appearance comparison of source vessel scenery.
Fixed bounding region from withheld source and observed landmark bounds, not
an exact moving-object image registration or a vessel engineering model."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');S=json.load(open(R/'moored-vessel-south-manual-marks-private.json'));out=[];sheet=Image.new('RGB',(960,520),'#222');draw=ImageDraw.Draw(sheet)
for j,i in enumerate((86,88)):
 src=Image.open(R/f'moored-vessel-south-native-source-reserve{i}-private.jpg').convert('RGB').resize((1120,680)).crop((300,260,980,560));a=Image.open(R/f'moored-vessel-front-scenic-{i}-prior-private.png').convert('RGB');b=Image.open(R/f'moored-vessel-front-scenic-{i}-candidate-private.png').convert('RGB');W,H=src.size;assert a.size==b.size==src.size,(a.size,b.size,src.size)
 m=S[str(i)];l=.8*(m['roundCenter'][0]-45)-300;r=.8*(m['bowTip'][0]+8)-300;top=.8*(m['roofFront'][1]-15)-260;bottom=.8*(m['bowTip'][1]+12)-260;yy,xx=np.mgrid[:H,:W];mask=(xx>l)&(xx<r)&(yy>top)&(yy<bottom);ref=np.asarray(src).astype(float)/255;ea=float(np.mean(abs(np.asarray(a).astype(float)[mask]/255-ref[mask])));eb=float(np.mean(abs(np.asarray(b).astype(float)[mask]/255-ref[mask])));out.append(dict(row=i,priorError=ea,candidateError=eb,reduction=1-eb/ea,pixels=int(mask.sum())))
 for k,(lab,im) in enumerate([('source',src),('prior',a),('visual candidate',b)]):
  crop=im.crop((int(l),int(top),int(r),int(bottom))).resize((320,230));sheet.paste(crop,(k*320,j*260+20));draw.text((k*320+4,j*260+4),str(i)+' '+lab,fill='white')
sheet.save(R/'moored-vessel-front-scenic-actual-comparison-private.jpg',quality=94);(R/'moored-vessel-front-scenic-actual-metrics-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)

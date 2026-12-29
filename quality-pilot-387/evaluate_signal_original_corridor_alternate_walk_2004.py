"""Compare actual walking renders for a named lighting configuration.
Brightness and color change only; no source radiometry or visual accuracy claim.
Read the recorded full configuration sidecar rather than guessing hashed names.
"""
import argparse,json,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
p=argparse.ArgumentParser();p.add_argument('mode',choices=('day','night'));p.add_argument('config_audit',type=Path);p.add_argument('label');a=p.parse_args();assert a.label.replace('-','').isalnum()
D=json.load(open(a.config_audit));cfg=D['renderConfiguration'];assert cfg['arguments'][0]==a.mode;v=cfg['artifactVariant']
base='forward-complete-endpoint-context-forward-canopy-vendor-display-region-cull-low-vegetation-crowd-intrinsic-vendor-native-actual-private.png';out=[];sheet=Image.new('RGB',(1536,1090),'#222');draw=ImageDraw.Draw(sheet)
weights=np.array([.2126,.7152,.0722]);
def luma(x):
 return x@weights,np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)@weights
for j,h in enumerate(('east-80','north-140')):
 prior=Image.open(R/f'original-corridor-sixth-{a.mode}-tour-{h}-{base}').convert('RGB');cand=Image.open(R/f'original-corridor-sixth-{a.mode}-tour-{h}-{v}-private.png').convert('RGB');assert prior.size==cand.size==(768,512)
 X,Y=[np.asarray(z,np.float32)/255 for z in (prior,cand)];H,W=X.shape[:2];y,x=np.indices((H,W));rr=dict(lowerPavement=(y>385)&(x>95)&(x<700),upperLeft=(y>10)&(y<125)&(x>90)&(x<320),scene=np.ones((H,W),bool));row=dict(view=h)
 for name,m in rr.items():
  vv=[]
  for z in (X,Y):
   enc,lin=luma(z[m]);vv.append(dict(encodedMean=float(enc.mean()),encodedMedian=float(np.median(enc)),linearMean=float(lin.mean())))
  row[name]=dict(prior=vv[0],candidate=vv[1],encodedMeanRatio=vv[1]['encodedMean']/max(vv[0]['encodedMean'],1.e-8),linearMeanRatio=vv[1]['linearMean']/max(vv[0]['linearMean'],1.e-8),meanAbsoluteRGBChange=float(np.abs(X[m]-Y[m]).mean()))
 out.append(row)
 for i,(name,im) in enumerate((('prior actual',prior),(a.label+' actual',cand))):
  xx=i*768;yy=j*545;draw.text((xx+5,yy+5),h+' '+name,fill='white');sheet.paste(im,(xx,yy+27))
baseout=R/f'original-corridor-{a.mode}-{a.label}'
sheet.save(str(baseout)+'-actual-comparison-private.jpg',quality=92);(Path(str(baseout)+'-luminance-private.json')).write_text(json.dumps(dict(config=cfg,views=out,limits='Matched synthetic renders; regional luminance/absolute color change, not photographic error or recovered radiometry.'),indent=2));print(json.dumps(out),flush=True)

"""Objective code-value and approximate linear luminance review of fixed
actual render regions, not source-photo error or measured night radiometry.
Report brightness changes and keep raw frames."""
import json,sys,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
variant=sys.argv[1] if len(sys.argv)>1 else 'night-fill';assert variant in ('night-fill','night-fill-strong')
base='forward-complete-endpoint-context-forward-canopy-vendor-display-region-cull-low-vegetation-crowd-intrinsic-vendor-native-actual-private.png'
out=[];sheet=Image.new('RGB',(1536,1090),'#222');draw=ImageDraw.Draw(sheet)
for j,heading in enumerate(('east-80','north-140')):
 p=R/f'original-corridor-sixth-night-tour-{heading}-{base}';prior=Image.open(p).convert('RGB')
 candidates=[q for q in R.glob(f'original-corridor-sixth-night-tour-{heading}-*{variant}*actual-private.png') if ('night-fill-strong' in q.name)==(variant=='night-fill-strong')];assert len(candidates)==1,candidates
 cand=Image.open(candidates[0]).convert('RGB');a,b=[np.array(im,np.float32)/255 for im in [prior,cand]];H,W=a.shape[:2];y,x=np.indices((H,W));ground=(y>385)&(x>95)&(x<700);sky=(y>10)&(y<125)&(x>90)&(x<320)
 m=dict(view=heading)
 for n,r in [('lowerGround',ground),('upperSky',sky)]:
  av=[]
  for z in [a,b]:
   rgb=z[r];enc=rgb@np.array([.2126,.7152,.0722]);lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)@np.array([.2126,.7152,.0722]);av.append(dict(encodedMean=float(enc.mean()),encodedMedian=float(np.median(enc)),linearMean=float(lin.mean())))
  m[n]=dict(prior=av[0],candidate=av[1],encodedMeanRatio=av[1]['encodedMean']/max(av[0]['encodedMean'],1e-8),linearMeanRatio=av[1]['linearMean']/max(av[0]['linearMean'],1e-8))
 out.append(m);print(m,flush=True)
 for i,(name,im) in enumerate([('prior actual',prior),(variant+' actual',cand)]):
  xx=i*768;yy=j*545;draw.text((xx+5,yy+5),heading+' '+name,fill='white');sheet.paste(im,(xx,yy+27))
sheet.save(R/f'original-corridor-night-{variant}-actual-comparison-private.jpg',quality=92);(R/f'original-corridor-night-{variant}-luminance-private.json').write_text(json.dumps(out,indent=2))

"""Fit repeated transverse paving courses from individual corrected-plane
training orthophotos, using robust independent per-camera contrast and
source-only coverage. No held-out photos enter the fit."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'south-native-pavement-atlas-private.json'));p0=json.load(open(R/'south-pavement-physical-stripes-private.json'));Q=np.load(R/'south-corrected-deck-training-ortho-private.npz');x=Q['x'];y=Q['y'];X,Y=np.meshgrid(x,y);rows=Q['rows'];chosen=[78,80,82];RGB=Q['rgb'];Valid=Q['valid'];out=[]
for stripe in p0['stripes']:
 cen=stripe['centerM'];initialWidth=stripe['widthM'];data=[]
 for i in chosen:
  j=np.flatnonzero(rows==i)[0];g=Valid[j]&(abs(X-cen)<2.1);v=RGB[j].mean(-1);data.append((X[g],Y[g],v[g]))
 best=None
 for slope in np.arange(-.055,.056,.011):
  for center in np.arange(cen-.55,cen+.56,.04):
   for width in np.arange(max(.20,initialWidth-.35),min(1.7,initialWidth+.36),.08):
    score=[];by=[]
    for i,(X0,Y0,V) in zip(chosen,data):
     dist=abs(X0-center-slope*Y0);inside=dist<width/2;flank=(dist>width/2+.065)&(dist<width/2+.45)
     ss=[]
     for j in range(10):
      y0=-5+j;reg=(Y0>=y0)&(Y0<y0+1);a=reg&inside;b=reg&flank
      if a.sum()<20 or b.sum()<20:continue
      ss.append(float(np.median(V[b])-np.median(V[a])))
     if len(ss)<5:continue
     value=float(np.median(ss));pos=float(np.mean(np.array(ss)>.025));score.append(value*pos);by.append(dict(row=i,contrast=value,bins=len(ss),positiveFraction=pos,bandEncoded=float(np.median(V[inside])),flankEncoded=float(np.median(V[flank]))))
    if len(score)<3:continue
    s=float(np.median(score))+.3*float(min(score))
    if best is None or s>best[0]:best=(s,center,slope,width,by)
 if best is None:continue
 s,c,a,w,by=best
 if min(z['contrast']for z in by)<.035 or min(z['positiveFraction']for z in by)<.55:continue
 band=float(np.median([z['bandEncoded']for z in by]));flank=float(np.median([z['flankEncoded']for z in by]));out.append(dict(centerM=float(c),slope=float(a),widthM=float(w),trainingByCamera=by,bandEncodedMedian=band,flankEncodedMedian=flank,physicalColorMultiplier=float(np.clip((band/max(flank,.01))**2,.42,.86))))
print(json.dumps(out,indent=2),flush=True);assert out
P=dict(center=D['center'],forward=D['forward'],side=D['side'],length=D['length'],width=D['width'],startAlong=D['startAlong'],stripes=out,limits='Source-only corrected-plane stripe profiles from three independent sharp training views. Actual training renderer needs material intensity calibration; independent actual reserve comparison required.')
(R/'south-corrected-deck-stripe-profiles-private.json').write_text(json.dumps(P,indent=2))

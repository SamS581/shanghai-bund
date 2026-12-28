"""Fit simple stripe bands to corroborated training-only stone atlas samples.
No source image is rendered as backdrop. The shader preserves existing
physical surface relief and uses the inferred world-plan stripe placement."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
D=json.load(open(R/'south-native-pavement-atlas-private.json'));a=np.asarray(Image.open(R/'south-native-pavement-atlas-private.png').convert('RGB')).astype(float)/255;m=np.asarray(Image.open(R/'south-native-pavement-mask-private.png')).astype(float)/255;H,N=m.shape;v=a.mean(-1);good=m>.55;Y,X=np.mgrid[:H,:N];xx=D['startAlong']+(X+.5)/N*D['length'];yy=((Y+.5)/H-.5)*D['width']
n=good.sum(0);q=np.array([np.median(v[good[:,i],i]) if n[i]>35 else np.nan for i in range(N)]);ok=np.isfinite(q);q=np.interp(np.arange(N),np.where(ok)[0],q[ok]);q=gaussian_filter1d(q,3);peaks,props=find_peaks(-q,prominence=.05,distance=80,width=4)
out=[];img=Image.fromarray(np.uint8(a*255));draw=ImageDraw.Draw(img)
for px in peaks:
 estimate=D['startAlong']+(px+.5)/N*D['length'];centers=np.arange(estimate-.65,estimate+.65,.04);slopes=np.arange(-.055,.056,.011);widths=np.arange(.20,1.31,.10);sample=good&(abs(xx-estimate)<2.1);x=xx[sample];y=yy[sample];vv=v[sample];best=None
 # Robust cross-band contrast, fragmented stripe support must still span
 # multiple separated spatial bins. No reserved image enters this fit.
 for slope in slopes:
  u=x-slope*y
  for center in centers:
   dist=abs(u-center)
   for width in widths:
    inside=dist<width/2;flank=(dist>width/2+.10)&(dist<width/2+.65)
    if inside.sum()<240 or flank.sum()<240:continue
    scores=[];counts=[]
    for y0 in np.linspace(-5,5,11)[:-1]:
     bi=(y>=y0)&(y<y0+1);ii=inside&bi;ff=flank&bi
     if ii.sum()<20 or ff.sum()<20:continue
     scores.append(float(np.median(vv[ff])-np.median(vv[ii])));counts.append(int(ii.sum()))
    if len(scores)<5:continue
    improvement=float(np.median(scores));positive=np.mean(np.array(scores)>.025);score=improvement*(.7+.3*positive)*min(1,len(scores)/8)
    if best is None or score>best[0]:best=(score,center,slope,width,improvement,positive,len(scores),int(inside.sum()),float(np.median(vv[inside])),float(np.median(vv[flank])))
 if best is None or best[4]<.045 or best[5]<.65:continue
 score,center,slope,width,contrast,pos,bins,count,band,flank=best
 out.append(dict(centerM=float(center),slope=float(slope),widthM=float(width),trainingContrast=float(contrast),positiveBinFraction=float(pos),crossBins=int(bins),supportedTexels=int(count),bandEncodedMedian=float(band),flankEncodedMedian=float(flank),physicalColorMultiplier=float(np.clip((band/max(flank,.01))**2,.42,.86))))
 for shift in (-width/2,width/2):
  x1=(center+slope*(-5)+shift-D['startAlong'])/D['length']*N;x2=(center+slope*5+shift-D['startAlong'])/D['length']*N;draw.line((x1,0,x2,H),fill='red',width=2)
print(json.dumps(out,indent=2),flush=True);assert out
D2=dict(center=D['center'],forward=D['forward'],side=D['side'],length=D['length'],width=D['width'],startAlong=D['startAlong'],stripes=out,limits='Source-correlated training-only pavement bands fitted on underlying ground plan; physically shaded band color on visible deck is a provisional candidate. Distinct reserved image comparison required.')
(R/'south-pavement-physical-stripes-private.json').write_text(json.dumps(D2,indent=2));img.save(R/'south-pavement-physical-stripes-fitting-private.jpg',quality=92)

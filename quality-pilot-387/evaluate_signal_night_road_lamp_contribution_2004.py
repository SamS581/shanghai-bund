"""Actual before/after night walking views and same-camera nearby reserve.
The newly source-supported street fixtures are in landward road context;
no direct matched night source photometry of those heads is available."""
import numpy as np,cv2,json
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent
def load(p):return cv2.imread(str(p))[...,::-1].astype(np.float32)/255
def stats(a,m):
 p=a[m];v=p@np.array([.2126,.7152,.0722]);return {'medianLuma':float(np.median(v)),'p75':float(np.quantile(v,.75)),'p90':float(np.quantile(v,.9)),'p99':float(np.quantile(v,.99)),'clippedBrightFraction':float((v>.96).mean())}
a=load(R/'northern-grounded-sign-walk-sign-road-night-private.png');b=load(R/'northern-grounded-sign-walk-road-lamps-night-private.png');h,w=a.shape[:2];yy,xx=np.indices((h,w))
masks={'landwardRoadContext':(xx>w*.04)&(xx<w*.48)&(yy>h*.37)&(yy<h*.65),'foregroundPavement':(xx>w*.08)&(xx<w*.92)&(yy>h*.78)&(yy<h*.96)}
rep={'limits':'Same actual walking camera; two source-confirmed head locations with inferred modeled night energy, not calibrated real night fixture photometry. Broad region diagnostics, no global exposure adjustment.','walking':{k:{'prior':stats(a,m),'localLamps':stats(b,m)}for k,m in masks.items()}}
D=json.loads((R/'nearby-night-geographic-priors-private.json').read_text())['anchors'];p=J/'signal-day-night-source-audit-1689/acquired-lighting-private'/D[5]['file'];src=cv2.resize(load(p),(650,488),interpolation=cv2.INTER_AREA);h,w=src.shape[:2];yy,xx=np.indices((h,w));m=(yy>=int(.73*h))&(yy<int(.94*h))&(xx>=int(.35*w))&(xx<int(.78*w))
rep['nearbyNightReserve5']={'source':stats(src,m)}
for v in ('cp1007prior','roadlamps'):
 f=R/f'northern-night-recheck-5-{v}-private.png'
 if f.exists():
  q=stats(load(f),m);q['relativeSourceMedianLumaError']=abs(q['medianLuma']-rep['nearbyNightReserve5']['source']['medianLuma']);rep['nearbyNightReserve5'][v]=q
print(json.dumps(rep,indent=2));(R/'northern-road-lamp-night-contribution-public.json').write_text(json.dumps(rep,indent=2))

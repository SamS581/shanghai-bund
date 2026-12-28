"""Actual matched local source53 render near confirmed lamp heads. Tiny
static local regions; independent source head alignment already validated."""
from pathlib import Path
import cv2,numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');D=json.loads((R/'northern-road-lamp-refined-private.json').read_text());i=53;w,h=750,562;src=cv2.resize(cv2.imread(str(R/f'northern-lawn-landward-reserve{i}-private.jpg'))[...,::-1],(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255;rep={}
for k in ('head11','head28'):
 p=np.array(D[k]['point']);v=(p-Q['C'][i])@Q['A'].T;uv=(v[:2]/v[2]*Q['K'][0,0]+Q['K'][:2,2])*np.array([w/1500,h/1125]);x,y=np.rint(uv).astype(int);yy,xx=np.indices((h,w));m=(xx-x)**2+(yy-y)**2<=7**2;sl=src@np.array([.2126,.7152,.0722]);sourceBright=sl>.63
 q={'fixedRegionPixels':int(m.sum()),'sourcePeakLuma':float(sl[m].max()),'sourceBrightPixels':int((m&sourceBright).sum())}
 for var in ('sign-road-combined','lamps-candidate','lamps-bloom'):
  f=R/f'northern-lawn-landward-reserve{i}-{var}-render-private.png'
  if not f.exists():continue
  a=cv2.imread(str(f));assert a is not None;a=a[...,::-1].astype(np.float32)/255;l=a@np.array([.2126,.7152,.0722]);q[var]={'fixedRegionRGBError':float(abs(a[m]-src[m]).mean()),'peakLuma':float(l[m].max()),'brightPixels':int((m&(l>.63)).sum())}
 rep[k]=q
print(json.dumps(rep,indent=2));(R/'northern-road-lamps-render-evaluation-public.json').write_text(json.dumps({'limits':'Fixed 7px-radius local reserve53 around each measured source head, unknown photometry, partial occlusion and nearby bright structures. Not scene-wide metric.','heads':rep},indent=2))

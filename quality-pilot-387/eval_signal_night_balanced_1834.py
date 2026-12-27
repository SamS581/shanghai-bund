"""Fixed rendered pavement and sky patches compared with nearby photos' encoded luminance ranges.
Not calibrated photometry, not aligned source-view MAE. Compare plausible lighting contrast.
"""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-night-light-test-1831';ref=json.load(open(J/'signal-night-reference-ranges-1821/night-photometric-ranges-public.json'))
ROIs={'west':{'litPaving':[30,285,190,345],'darkerPaving':[300,325,475,380],'upperSky':[268,4,292,23]},'forward':{'litPaving':[465,290,625,365],'darkerPaving':[120,320,270,380],'upperSky':[40,20,180,65],'lowerSky':[35,135,125,160]}}
def data(pic,roi):
 a=np.asarray(pic.crop(tuple(roi)),float);y=a@np.array([.2126,.7152,.0722]);return {'medianY8':float(np.median(y)),'p10p90Y8':np.percentile(y,[10,90]).tolist(),'fractionOver220':float((y>220).mean()),'medianRGB8':np.median(a.reshape(-1,3),axis=0).tolist()}
report={'limits':'Manual fixed ground/sky rectangles in rendered image, compared only to encoded luminance ranges from uncalibrated nearby photos. Separate training and reserve ranges do not imply camera-aligned photometric test. Rendered pavement includes physically shaded slab material, no emissive source photos.','sourceTraining':ref['trainingRanges'],'sourceReserve':ref['reserveRanges'],'rows':[]}
mont=Image.new('RGB',(1280,4*426),'#222222');draw=ImageDraw.Draw(mont)
for j,lab in enumerate(['baseline','A','B','C']):
 for i,view in enumerate(['west','forward']):
  p=O/f'{lab}-{view}.png'
  if not p.exists():continue
  pic=Image.open(p).convert('RGB');stats={k:data(pic,roi)for k,roi in ROIs[view].items()};val=[]
  for k,s in stats.items():
   if k in ['litPaving','darkerPaving']:
    target=ref['trainingRanges'][k]['median'];val.append(abs(s['medianY8']-target))
  report['rows'].append({'variant':lab,'view':view,'fixedROIs':ROIs[view],'stats':stats,'meanAbsoluteEncodedPavingTargetGap':float(np.mean(val))})
  x=i*640;y=j*426;mont.paste(pic,(x,y+24));draw.text((x+4,y+5),f'{lab} {view}',fill='white')
(O/'night-light-evaluation-public.json').write_text(json.dumps(report,indent=2));mont.save(O/'actual-night-light-comparison-private.jpg',quality=92)
for r in report['rows']:print(r['variant'],r['view'],{k:round(q['medianY8'],1) for k,q in r['stats'].items()},'gap',round(r['meanAbsoluteEncodedPavingTargetGap'],1))

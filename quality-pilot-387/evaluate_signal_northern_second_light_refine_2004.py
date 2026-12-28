"""Same actual calibrated-geographic night camera pairs plus local reserve;
compare broad pavement appearance and clipping, not exact calibrated
photometry, due unknown photo exposure, moving people and source optics."""
from pathlib import Path
import numpy as np,cv2,json
from PIL import Image,ImageDraw,ImageFont
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';D=json.loads((R/'nearby-night-geographic-priors-private.json').read_text())['anchors'];rows=[];o=Image.new('RGB',(1300,1020),'#20242b');draw=ImageDraw.Draw(o);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
for j,i in enumerate((0,2,5)):
 srcf=J/'signal-day-night-source-audit-1689/acquired-lighting-private'/D[i]['file'];src=Image.open(srcf).convert('RGB').resize((650,488),Image.Resampling.LANCZOS);imgs=[src];row={'sourceRole':'localReserve'if i==5 else 'lightTraining'}
 def stats(im):
  a=np.asarray(im,dtype=np.float32)/255;h,w=a.shape[:2];r=a[int(.73*h):int(.94*h),int(.35*w):int(.78*w)];l=r@np.array([.2126,.7152,.0722]);allL=a@np.array([.2126,.7152,.0722]);return {'medianLuma':float(np.median(l)),'p25':float(np.quantile(l,.25)),'p75':float(np.quantile(l,.75)),'p90':float(np.quantile(l,.9)),'medianRGB':np.median(r.reshape(-1,3),axis=0).tolist(),'foregroundClippedFraction':float(np.mean(l>.96)),'wholeFrameClippedFraction':float(np.mean(allL>.96))}
 row['source']=stats(src)
 for tag in ('cp1025prior','cp1025warm'):
  p=R/f'northern-night-recheck-{i}-{tag}-private.png'
  if not p.exists():continue
  im=Image.open(p).convert('RGB');q=stats(im);q['sourceMedianLumaAbsError']=abs(q['medianLuma']-row['source']['medianLuma']);q['medianRGBAbsError']=float(np.abs(np.array(q['medianRGB'])-np.array(row['source']['medianRGB'])).mean());row[tag]=q;imgs.append(im)
 rows.append(row)
 for k,img in enumerate(imgs):o.paste(img.resize((433,325),Image.Resampling.LANCZOS),(k*433,j*340+15));draw.text((k*433+4,j*340),('Nearby source','Current physical scene','Warmer local light trial')[k],font=font,fill='white')
rep={'limits':'Same actual camera pairs; geographic/angular photo prior, possible exposure and moving people differences. Four existing source-located promenade lights only, not calibrated source lumens. Fixed foreground pavement region.','views':rows};print(rep,flush=True);(R/'northern-night-second-refine-eval-public.json').write_text(json.dumps(rep,indent=2));o.save(R/'cp1025-night-warm-proof-private.jpg',quality=94)

"""Actual current combined north skyline, same two public appearance reserve
cameras used in 1139 (geometry-only registration), two walking-eye views.
Fixed masks retain exclusion around five pose-calibration features."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-fallback-1319-actual';prior=p/'north-clean-1316-actual';src=p/'north-day-holdout-473';cases=['held-00','held-03','walk-day','walk-translated-day'];rows=[];out=Image.new('RGB',(1500,400*len(cases)),'#222');dr=ImageDraw.Draw(out)
for i,k in enumerate(cases):
 fs=[prior/'clean'/(k+'-oidn.png'),d/'fallback'/(k+'-oidn.png')]
 if i==3 and fs[1].exists() and not fs[0].exists():
  im=Image.open(fs[1]);im.thumbnail((750,375));out.paste(im,(500,i*400));dr.text((505,i*400+378),k+' corrected actual translated position (no matched base)',fill='white');rows.append({'case':k,'actual':True,'walkingEye':True,'novelTranslatedOnly':True});continue
 if not all(f.exists() for f in fs):continue
 ims=[Image.open(x).convert('RGB') for x in fs];w,h=ims[0].size;A=[np.asarray(x,'f4')/255 for x in ims];row={'case':k,'actual':True,'walkingEye':i>=2}
 if i<2:
  j=int(k.split('-')[-1]);key=f'day-held-{j:02d}';ref=Image.open(src/(key+'-ref.png')).convert('RGB').resize((w,h),Image.Resampling.LANCZOS);R=np.asarray(ref,'f4')/255;mask=np.asarray(Image.open(src/(key+'-mask.png')).convert('L').resize((w,h),Image.Resampling.NEAREST))>0;controls={0:[(422.6,150.5),(317.6,171.6),(426,198.3),(319,198.5),(497,36)],3:[(229.1,133.6),(125.8,162.4),(231,206),(127,201.5),(330,91)]};yy,xx=np.mgrid[:h,:w]
  for x,y in controls[j]:mask&=((xx-x*w/512)**2+(yy-y*h/384)**2)>16**2
  x,y=[float(abs(a[mask]-R[mask]).mean()) for a in A];row.update({'pixels':int(mask.sum()),'priorMAE':x,'cleanMAE':y,'relativeImprovementPct':100*(1-y/max(x,1e-8))});ims=[ref]+ims;labels=['registered public reserve','prior corrected day','physical fallback + corrected day']
 else:labels=['prior corrected day','physical fallback + corrected day'];row['meanRGBChange']=float(abs(A[1]-A[0]).mean())
 for j,im in enumerate(ims):
  im.thumbnail((500,375));out.paste(im,(500*j,i*400));dr.text((500*j+3,i*400+378),k+' '+labels[j],fill='white')
 rows.append(row);print(row,flush=True)
out.save(d/'comparison-1319-private.jpg',quality=94);(d/'evaluation-1319-public.json').write_text(json.dumps({'rows':rows,'limits':'Current full physical scene static day-only correction, both variant render paths equivalent except geometry and source camera/visibility hook. Two appearance reserves with geometry control only, two novel walk positions. No out-of-view photo colors used.'},indent=2))

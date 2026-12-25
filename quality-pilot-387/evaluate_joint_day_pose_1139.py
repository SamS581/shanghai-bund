"""Actual frozen whole-photo public day validation at matched calibrated
cameras; separately show novel ordinary eye-height day/night walks. 
Neither private nor public heldout colors are used for fitting."""
import json,sys,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent;src=p/'north-day-holdout-473';root=p/'joint-day-1139-actual';variants=sys.argv[1:] or ['jointday','jointmode'];cases=['held-0','held-3'];n=2+len(variants)
out=Image.new('RGB',(640*n,len(cases)*510),'#202020');dr=ImageDraw.Draw(out);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',20);rows=[]
for i,k in enumerate(cases):
 a=Image.open(root/'base'/(k+'-oidn.png')).convert('RGB');w,h=a.size;A=np.asarray(a,'f4')/255.
 if i<2:
  j=int(k.split('-')[-1]);key=f'day-held-{j:02d}';reference=Image.open(src/(key+'-ref.png')).convert('RGB').resize((w,h),Image.Resampling.LANCZOS);ref=np.asarray(reference,'f4')/255.
  mask=np.asarray(Image.open(src/(key+'-mask.png')).convert('L').resize((w,h),Image.Resampling.NEAREST))>0
  controls={0:[(422.6,150.5),(317.6,171.6),(426,198.3),(319,198.5),(497,36)],3:[(229.1,133.6),(125.8,162.4),(231,206),(127,201.5),(330,91)]};yy,xx=np.mgrid[:h,:w];
  for x,y in controls[j]:mask&=((xx-x*w/512)**2+(yy-y*h/384)**2)>16**2
  out.paste(reference.resize((640,480)),(0,i*510));base=np.abs(A-ref).mean(-1)
 else:mask=None
 out.paste(a.resize((640,480)),(640,i*510))
 row={'case':k,'variants':{},'novelEyeHeight':i>=2}
 if mask is not None:row.update({'pixels':int(mask.sum()),'baseMaskedMAE':float(base[mask].mean()),'baseWholeMAE':float(base.mean())})
 for j,v in enumerate(variants,2):
  b=Image.open(root/v/(k+'-oidn.png')).convert('RGB');assert b.size==a.size;B=np.asarray(b,'f4')/255.;out.paste(b.resize((640,480)),(j*640,i*510))
  if mask is not None:
   e=np.abs(B-ref).mean(-1);row['variants'][v]={'maskedMAE':float(e[mask].mean()),'wholeMAE':float(e.mean()),'maskedReduction':float(1-e[mask].mean()/base[mask].mean())}
  else:row['variants'][v]={'meanAbsChange':float(np.abs(B-A).mean())}
 rows.append(row)
 for j,v in enumerate(['Independent source' if i<2 else 'No matched eye-height source','Existing physical scene',*variants]):dr.text((640*j+4,510*i+483),k+' | '+v,fill='white',font=font)
out.save(root/'day-pose-1139-comparison-private.jpg',quality=94)
(root/'day-pose-1139-evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Public daytime appearance reserve with geometry-only registered camera from 1138; same corrected pose and fixed masks for all variants. Exclude 5 annotated controls from photometric score. Descriptive whole photo error includes people/water and unrelated objects. No held-out colors used for fit. Inferred night emission not validated photometrically.'},indent=2));print(json.dumps(rows,indent=2))

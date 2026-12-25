"""Actual frozen whole-photo public day validation at matched calibrated
cameras; separately show novel ordinary eye-height day/night walks. 
Neither private nor public heldout colors are used for fitting."""
import json,sys,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent;src=p/'north-day-holdout-473';root=p/'joint-day-1110-actual';variants=sys.argv[1:] or ['jointday','jointmode'];cases=['held-0','held-3','north-eye-day','north-eye-night'];n=2+len(variants)
out=Image.new('RGB',(640*n,4*510),'#202020');dr=ImageDraw.Draw(out);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',20);rows=[]
for i,k in enumerate(cases):
 a=Image.open(root/'base'/(k+'-oidn.png')).convert('RGB');w,h=a.size;A=np.asarray(a,'f4')/255.
 if i<2:
  j=int(k.split('-')[-1]);key=f'day-held-{j:02d}';reference=Image.open(src/(key+'-ref.png')).convert('RGB').resize((w,h),Image.Resampling.LANCZOS);ref=np.asarray(reference,'f4')/255.
  mask=np.asarray(Image.open(src/(key+'-mask.png')).convert('L').resize((w,h),Image.Resampling.NEAREST))>0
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
out.save(root/'day-mode-1114-comparison-private.jpg',quality=94)
(root/'day-mode-1114-evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual matched public daytime reserve, fixed prior masks; no night source at translated station. Descriptive whole photo error includes people/water and unrelated objects. No held-out colors used for fit. Inferred night emission not validated photometrically.'},indent=2));print(json.dumps(rows,indent=2))

"""Actual before/after endpoint candidate, independent frozen lower-scene
masks plus actual walking-height view comparisons. No source photo at eye."""
import json,numpy as np,sys
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
p=Path(__file__).resolve().parent;d=p/'endpoint-surface-1054-actual';s=p/'endpoint-surface-1052';source=p/'endpoint-native-1044';font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',22)
base,variant,direction=sys.argv[1:4];assert direction in ('north','south');keys=['north-holdout--195.41','north-eye'] if direction=='north' else ['south-holdout-281.92','south-eye'];rows=[]
out=Image.new('RGB',(2100,2*507),'#222');dr=ImageDraw.Draw(out)
for i,k in enumerate(keys):
 A=Image.open(d/(k+'-'+base+'-oidn.png')).convert('RGB');B=Image.open(d/(k+'-'+variant+'-oidn.png')).convert('RGB');a=np.asarray(A,dtype='f4')/255.;b=np.asarray(B,dtype='f4')/255.;w,h=A.size
 out.paste(A,(700,i*507));out.paste(B,(1400,i*507))
 if 'holdout' in k:
  ref=Image.open(source/(k+'-private.jpg')).convert('RGB').resize((w,h),Image.Resampling.LANCZOS);r=np.asarray(ref,dtype='f4')/255.;out.paste(ref,(0,i*507))
  ea=np.abs(a-r).mean(2);eb=np.abs(b-r).mean(2);row={'case':k,'baseWholeMAE':float(ea.mean()),'candidateWholeMAE':float(eb.mean())}
  for typ in ['ground','static']:
   m=np.asarray(Image.open(s/(k+'-'+typ+'-1063.png')).resize((w,h),Image.Resampling.NEAREST))>0
   row[typ+'Pixels']=int(m.sum());row[typ+'BaseMAE']=float(ea[m].mean());row[typ+'CandidateMAE']=float(eb[m].mean())
  rows.append(row)
 else:rows.append({'case':k,'novelEyeHeight':True,'meanAbsChange':float(np.abs(a-b).mean()),'matchedReference':False})
 for j,label in enumerate(['Actual reserved source' if 'holdout' in k else 'No eye-height reference',base,variant]):dr.text((j*700+8,i*507+477),k+' | '+label,font=font,fill='white')
out.save(d/(variant+'-1120-comparison-private.jpg'),quality=93)
rep={'rows':rows,'limits':'Matched source poses frozen; dynamic people differ and are excluded from static/ground masks. Eye-height views are actual same-camera visual comparisons only. Candidate exterior geometry not new navigation.'};(d/(variant+'-1120-evaluation-public.json')).write_text(json.dumps(rep,indent=2));print(rep)

"""Actual extension activity and atlas-disabled candidate vs prior deck.
Use frozen source ground and static masks; anonymous population coverage
is descriptive and no exact person match is expected."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent;d=p/'endpoint-surface-1054-actual';s=p/'endpoint-surface-1052';source=p/'endpoint-native-1044'
keys=['north-holdout--195.41','south-holdout-281.92','north-eye','south-eye'];font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',20);out=Image.new('RGB',(2100,4*507),'#222');dr=ImageDraw.Draw(out);rows=[]
for i,k in enumerate(keys):
 A=Image.open(d/(k+'-deck-oidn.png')).convert('RGB');B=Image.open(d/(k+'-activity-oidn.png')).convert('RGB');a=np.asarray(A,dtype='f4')/255.;b=np.asarray(B,dtype='f4')/255.;w,h=A.size;out.paste(A,(700,i*507));out.paste(B,(1400,i*507))
 row={'case':k}
 if 'holdout' in k:
  I=Image.open(source/(k+'-private.jpg')).convert('RGB').resize((w,h),Image.Resampling.LANCZOS);ref=np.asarray(I,dtype='f4')/255.;out.paste(I,(0,i*507));ea=np.abs(a-ref).mean(-1);eb=np.abs(b-ref).mean(-1);row.update({'deckWholeMAE':float(ea.mean()),'activityWholeMAE':float(eb.mean())})
  for typ in ['ground','static']:
   m=np.asarray(Image.open(s/(k+'-'+typ+'-1063.png')).resize((w,h),Image.Resampling.NEAREST))>0;row[typ]={'pixels':int(m.sum()),'deckMAE':float(ea[m].mean()),'activityMAE':float(eb[m].mean())}
 else:row['meanAbsChange']=float(np.abs(a-b).mean());row['novelEyeHeight']=True
 rows.append(row)
 for j,l in enumerate(['Actual source' if 'holdout' in k else 'No eye reference','Deck candidate','Deck + anonymous activity']):dr.text((j*700+4,i*507+477),k+' | '+l,font=font,fill='white')
out.save(d/'activity-1070-comparison-private.jpg',quality=93);(d/'activity-1070-evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual matched physical renderer. Crowd and tree locations inferred, dynamic people cannot match independent snapshots. Static masks exclude source people, but synthetic people may occlude source static regions; image errors are descriptive. No new navigation.'},indent=2));print(rows)

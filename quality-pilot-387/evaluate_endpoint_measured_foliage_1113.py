"""Evaluate bounded measured foliage candidate against previous sparse tree
model with same cameras and anonymous visitor distribution. Frozen ground
and static masks; hand-traced foliage silhouettes from reference only.
Translated views are descriptive and do not pretend to be held-out photos."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent;d=p/'endpoint-surface-1054-actual';s=p/'endpoint-surface-1052';source=p/'endpoint-native-1044'
keys=['north-holdout--195.41','south-holdout-281.92','north-eye','south-eye']
# Reference-only broad silhouette polygons in normalized coordinates.
# Exclude the sky, city, source pedestrians, and visible pavement.
polys=[[(0,.245),(.13,.28),(.22,.33),(.35,.347),(.43,.38),(.40,.41),(.30,.42),(.18,.413),(0,.42)],
       [(.585,.372),(.64,.26),(.70,.21),(.77,.18),(.84,.123),(.91,.086),(1,.052),(1,.46),(.89,.45),(.78,.45),(.68,.453),(.61,.465)]]
out=Image.new('RGB',(2100,4*507),'#222');dr=ImageDraw.Draw(out);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',20);rows=[]
for i,k in enumerate(keys):
 A=Image.open(d/(k+'-activity-oidn.png')).convert('RGB');B=Image.open(d/(k+'-leafdepth-oidn.png')).convert('RGB');a=np.asarray(A,dtype='f4')/255.;b=np.asarray(B,dtype='f4')/255.;w,h=A.size;out.paste(A,(700,i*507));out.paste(B,(1400,i*507))
 row={'case':k}
 if i<2:
  I=Image.open(source/(k+'-private.jpg')).convert('RGB').resize((w,h),Image.Resampling.LANCZOS);ref=np.asarray(I,dtype='f4')/255.;out.paste(I,(0,i*507));ea=np.abs(a-ref).mean(-1);eb=np.abs(b-ref).mean(-1);row.update({'previousWholeMAE':float(ea.mean()),'candidateWholeMAE':float(eb.mean())})
  for typ in ['ground','static','foliage']:
   if typ=='foliage':
    R=Image.new('L',(w,h));ImageDraw.Draw(R).polygon([(int(x*w),int(y*h)) for x,y in polys[i]],fill=255);m=np.asarray(R)>0
   else:m=np.asarray(Image.open(s/(k+'-'+typ+'-1063.png')).resize((w,h),Image.Resampling.NEAREST))>0
   row[typ]={'pixels':int(m.sum()),'previousMAE':float(ea[m].mean()),'candidateMAE':float(eb[m].mean()),'relativeErrorReduction':float(1-eb[m].mean()/ea[m].mean())}
 else:row['meanAbsChange']=float(np.abs(a-b).mean());row['novelEyeHeight']=True
 rows.append(row)
 for j,l in enumerate(['Actual source' if i<2 else 'No eye reference','Sparse modeled canopy','Stereo-supported canopy']):dr.text((j*700+4,i*507+477),k+' | '+l,font=font,fill='white')
out.save(d/'leafdepth-1113-comparison-private.jpg',quality=93)
(d/'leafdepth-1113-evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Matched physical renders; source-only broad foliage mask, frozen ground/static areas. Outside surveyed endpoint boundary; stereo voxels corroborated, individual leaves/branches not measured. Eye-height scenes have no matching source photos. No new navigation.'},indent=2));print(json.dumps(rows,indent=2))

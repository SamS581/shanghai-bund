"""Matched reserve river-region radiance and local ripple statistics, plus
translated eye-height actual comparisons. Dynamic ripples cannot match each
individual pixel; MAE is secondary descriptive appearance, not a wave fit."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter,minimum_filter
p=Path('quality-pilot-387');src=p/'metric-river-1127/holdout-1129';root=p/'metric-river-1468-actual';cases=['water-held-0','water-held-1','water-held-2','north-eye-day','south-eye-night'];out=Image.new('RGB',(1536,5*355),'#222');dr=ImageDraw.Draw(out);rows=[]
def stats(rgb,m):
 y=rgb@np.array([.2126,.7152,.0722]);lo=gaussian_filter(y*m,4)/np.maximum(gaussian_filter(m.astype('f4'),4),.001);hp=y-lo
 def ac(axis):
  vals=[]
  for k in range(1,12):
   a=(slice(None),slice(k,None)) if axis==1 else (slice(k,None),slice(None));b=(slice(None),slice(None,-k)) if axis==1 else (slice(None,-k),slice(None));mask=m[a]&m[b]
   x=hp[a][mask];z=hp[b][mask]
   if len(x)<100:break
   x-=x.mean();z-=z.mean();v=float((x*z).mean()/max(np.sqrt((x*x).mean()*(z*z).mean()),1e-8))
   if v<=0:break
   vals.append(v)
  return 1+sum(vals)
 l=ac(1);h=ac(0);return {'lumaP10P50P90':np.quantile(y[m],[.1,.5,.9]).tolist(),'horizontalCorrelationPx':l,'verticalCorrelationPx':h,'aspectRatio':l/h,'highpassStd':float(hp[m].std())}
for j,k in enumerate(cases):
 A=Image.open(root/'base'/(k+'-oidn.png')).convert('RGB');B=Image.open(root/'spectral'/(k+'-oidn.png')).convert('RGB');a=np.asarray(A,'f4')/255.;b=np.asarray(B,'f4')/255.;row={'view':k,'matched':j<3};out.paste(A.resize((512,339)),(512,j*355));out.paste(B.resize((512,339)),(1024,j*355))
 if j<3:
  I=Image.open(src/(k+'-private.png')).convert('RGB');r=np.asarray(I,'f4')/255.;m=np.asarray(Image.open(src/(k+'-mask-private.png')))>0;m=minimum_filter(m.astype('u1'),size=3)>0;out.paste(I.resize((512,339)),(0,j*355));row.update({'maskPixels':int(m.sum()),'source':stats(r,m),'base':stats(a,m),'candidate':stats(b,m),'baseWaterMAE':float(np.abs(r-a)[m].mean()),'candidateWaterMAE':float(np.abs(r-b)[m].mean())})
 else:row['meanAbsChange']=float(np.abs(b-a).mean())
 rows.append(row)
 for i,name in enumerate(['Actual heldout' if j<3 else 'No matching eye source','Base physical','Dual spectral physical']):dr.text((512*i+4,j*355+340),k+' '+name,fill='white')
out.save(root/'river-spectrum-1468-comparison-private.jpg',quality=93);(root/'evaluation-1468-public.json').write_text(json.dumps({'rows':rows,'limits':'Matched native water areas, dynamic water radiance varies. High-frequency image correlation descriptive. Translated eye views actual but no matched source.'},indent=2));print(json.dumps(rows,indent=2))

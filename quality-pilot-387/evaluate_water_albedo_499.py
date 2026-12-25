"""Actual independent water-region A/B; fixed water and skyline masks
predeclared before looking at HDR renders. No moving boats/people/lamp regions."""
import numpy as np,json
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');q=p/'lamp-pier-493-actual';d=p/'rail-holdout-493';out=[]
cases={'142.73-holdout':(25,136,349,194,145),'163.88-holdout':(86,137,351,212,50),'247.60-holdout':(86,137,326,201,83)}
Y,X=np.mgrid[0:384,0:384]
for key,(x0,y0,x1,y1,pole) in cases.items():
 f=q/'albedo499'/(key+'.png')
 if not f.exists():continue
 A=np.asarray(Image.open(d/(key+'.jpg')).convert('RGB'),dtype='f4')/255.;B=np.asarray(Image.open(q/'bay497'/(key+'.png')).convert('RGB'),dtype='f4')/255.;C=np.asarray(Image.open(f).convert('RGB'),dtype='f4')/255.
 M=(X>=x0)&(X<=x1)&(Y>=y0)&(Y<=y1)&(abs(X-pole)>12);S=(X>25)&(X<350)&(Y>8)&(Y<129)
 def stats(a):
  lum=(a@np.array([.2126,.7152,.0722]));red=a[...,0]-(a[...,1]+a[...,2])/2
  return {'waterRgbMAE':float(np.abs(A-a)[M].mean()),'waterMeanLuminance':float(lum[M].mean()),'waterRedExcess95':float(np.percentile(red[M],95)),'skylineMAE':float(np.abs(A-a)[S].mean())}
 out.append({'case':key,'maskPixels':int(M.sum()),'reference':stats(A),'baseline':stats(B),'candidate':stats(C)})
r={'views':out,'complete':len(out)==3,'limits':'Physically fitted dusk water albedo only; reference has changing conditions, and direct skyline geometry is still approximate.'}
if out:
 r['waterMeanRelativeImprovement']=1-np.mean([x['candidate']['waterRgbMAE'] for x in out])/np.mean([x['baseline']['waterRgbMAE'] for x in out])
 r['skylineMeanRelativeImprovement']=1-np.mean([x['candidate']['skylineMAE'] for x in out])/np.mean([x['baseline']['skylineMAE'] for x in out])
(p/'lamp-pier-493-actual'/'albedo499-evaluation.json').write_text(json.dumps(r,indent=2));print(r)

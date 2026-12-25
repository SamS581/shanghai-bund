"""Evaluate actual native-grain material from a fixed whole-photo holdout
using fixed unobscured stone regions; separately compare translated view
texture strength (no false reference or novel-view ground truth)."""
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');q=p/'stone-grain-496-actual';d=p/'rail-holdout-493';ref=Image.open(d/'92.93-holdout.jpg').convert('RGB')
mask=Image.new('L',ref.size);dr=ImageDraw.Draw(mask);dr.polygon([(7,277),(77,268),(96,289),(74,370),(8,372)],fill=255);dr.polygon([(165,261),(205,253),(207,301),(161,309)],fill=255);M=np.asarray(mask)>127
mask.save(q/'fixed-ground-mask.png')
def stat(im,mask):
 a=np.asarray(im,dtype='f4')/255.;lum=a@np.array([.2126,.7152,.0722],'f4');B=cv2.GaussianBlur(lum,(0,0),1.2);r=lum/np.maximum(B,.04)-1;ms=cv2.erode(mask.astype('u1'),np.ones((7,7),'u1'))>0;return float(np.std(r[ms]))
A=np.asarray(ref,dtype='f4')/255.;out={'referenceRelativeHighpassRMS':stat(ref,M),'views':[]}
for label in ['92.93-holdout','walk']:
 row={'case':label}
 for var in ['baseline','candidate']:
  f=q/(label+'-'+var+'-oidn.png')
  if not f.exists():continue
  im=Image.open(f).convert('RGB')
  if label=='92.93-holdout':
   im=im.resize(ref.size,Image.Resampling.LANCZOS);b=np.asarray(im,dtype='f4')/255.;row[var]={'fixedRGBMAE':float(np.abs(A-b)[M].mean()),'relativeHighpassRMS':stat(im,M)}
  else:
   a=np.zeros((im.height,im.width),bool);a[int(.62*im.height):int(.94*im.height),int(.18*im.width):int(.82*im.width)]=1;row[var]={'translatedGroundRelativeHighpassRMS':stat(im,a)}
 out['views'].append(row)
out['complete']=all('candidate' in r and 'baseline' in r for r in out['views']);out['limits']='Native material-style grain is not a spatially exact photographed surface. Compare OIDN denoised actual renders of equal settings. Reference resolution is 384; translated view has no true low-height source.'
(q/'evaluation.json').write_text(json.dumps(out,indent=2));print(out)

"""Real same-camera scene comparison; compare affected generic materials
against aggregate appearance prior, not source pixelwise matching."""
import os;os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
from pathlib import Path
from PIL import Image,ImageDraw
import cv2,numpy as np,json
from scipy.ndimage import binary_erosion
p=Path('quality-pilot-387');d=p/'west-night-window-prior-948-actual';r=json.load(open(p/'west-night-window-prior-946/window-prior-946-public.json'));target=float(r['brightAreaFractionQuantiles'][2]);targetLuma=float(np.median([q['brightMedianDisplayLuma'] for q in r['regions']]))
out=Image.new('RGB',(1536,2*808),'#222');g=ImageDraw.Draw(out);rows=[]
for j,key in enumerate(['central','southern']):
 I=[];A=[]
 for i,v in enumerate(['base','candidate']):
  im=Image.open(d/(key+'-'+v+'-oidn.png')).convert('RGB');out.paste(im,(i*768,j*808));g.text((i*768+7,j*808+774),key+' '+v+' actual eye render',fill='white');I.append(np.asarray(im,dtype='f4')/255.)
  x=cv2.imread(str(d/(key+'-'+v)/'mat-isolate-0001.exr'),cv2.IMREAD_UNCHANGED);assert x is not None
  if x.ndim==3:x=x[:,:,0]
  A.append(binary_erosion(np.abs(x-947)<.01,iterations=1))
 m=A[0]&A[1];assert m.sum()>100,(key,int(m.sum()));Image.fromarray(m.astype('u1')*255).save(d/(key+'-material-mask.png'))
 q={'case':key,'maskPixels':int(m.sum()),'matrixMaskIOU':float((A[0]&A[1]).sum()/max(1,(A[0]|A[1]).sum()))}
 for k,img in zip(['base','candidate'],I):
  Y=img@np.array([.2126,.7152,.0722]);lum=Y[m];bright=lum>max(.16,float(np.median(lum))+.09)
  q[k]={'medianDisplayLuma':float(np.median(lum)),'brightAreaFrac':float(bright.mean()),'brightMedianDisplayLuma':float(np.median(lum[bright])) if bright.any() else None,'brightAreaAbsolutePriorError':float(abs(bright.mean()-target)),'brightMedianPriorError':float(abs(np.median(lum[bright])-targetLuma)) if bright.any() else None}
 rows.append(q)
out.save(d/'comparison-proof.jpg',quality=95);(d/'evaluation-public.json').write_text(json.dumps({'rows':rows,'trainingPriorMedianBrightArea':target,'trainingPriorMedianBrightLuma':targetLuma,'limits':'Actual matched new-view scene comparisons using affected material indices. Training source aggregate distribution is not exact view ground truth. No pixelwise or scene-wide realism claim.'},indent=2));print(rows)

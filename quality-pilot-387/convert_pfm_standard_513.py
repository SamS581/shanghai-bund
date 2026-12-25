"""Convert actual linear PFM radiance to documented Standard sRGB view
(exposure 0, gamma 1, no look). Compare original render as validation."""
from pathlib import Path
import numpy as np,sys,json
from PIL import Image
d=Path(sys.argv[1])
for k in ['beauty','denoised']:
 with (d/(k+'.pfm')).open('rb') as f:
  assert f.readline().strip()==b'PF';w,h=map(int,f.readline().split());scale=float(f.readline());a=np.frombuffer(f.read(),dtype='<f4' if scale<0 else '>f4').reshape(h,w,3)
 assert np.isfinite(a).all();a=np.flipud(np.clip(a,0,1));o=np.clip(np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055),0,1);Image.fromarray(np.uint8(o*255+.5)).save(d/(k+'-standard.png'))
a=np.asarray(Image.open(d/'actual.png').convert('RGB')).astype('f4')/255;b=np.asarray(Image.open(d/'beauty-standard.png').convert('RGB')).astype('f4')/255
r={'fixedStandardExposure':0,'gamma':1,'rawDisplayMAE':float(np.abs(a-b).mean()),'sameShape':a.shape==b.shape};(d/'display-validation.json').write_text(json.dumps(r,indent=2));print(r)

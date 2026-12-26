"""Same-camera RGB error on original source alpha and model-supported alpha.
Private original source crops never enter the public result."""
from pathlib import Path
from PIL import Image
import numpy as np,json,sys
O=Path(sys.argv[1]);d=json.load(open(O/sys.argv[2]));suffix=sys.argv[3] if len(sys.argv)>3 else 'preview'
out={}
for n in d['reserve']:
 b=Image.open(O/(n+'-baseline-'+suffix+'.png')).convert('RGB')
 c=Image.open(O/(n+'-native-'+suffix+'.png')).convert('RGB')
 a=Image.open(O/(n+'-source-private.png')).convert('RGBA').resize(b.size,Image.Resampling.LANCZOS)
 g=Image.open(O/(n+'-new-gated-private.png')).convert('RGBA').resize(b.size,Image.Resampling.LANCZOS)
 v=np.array(a)[:,:,:3]/255; x=np.array(b)/255;y=np.array(c)/255
 out[n]={}
 for key,im in [('originalAlpha',a),('newGeometryAlpha',g)]:
  m=np.array(im)[:,:,3]>220
  if not m.any():continue
  e0=abs(v-x)[m].mean();e1=abs(v-y)[m].mean()
  out[n][key]={'pixels':int(m.sum()),'baselineMAE':float(e0),'candidateMAE':float(e1),'improvementPct':float(100*(1-e1/e0))}
(O/('native-lighting-eval-'+suffix+'-public.json')).write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

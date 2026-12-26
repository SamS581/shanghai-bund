from PIL import Image
import numpy as np,json
from pathlib import Path
O=Path(__file__).resolve().parent
# Source terminal body and red floral patches manually bounded in training source crops.
coords={58:[(608,322,638,344),(604,348,645,367)],59:[(590,327,621,343),(586,348,623,365)],60:[(582,322,610,342),(580,347,615,362)],61:[(568,323,601,341),(567,348,607,364)]}
red=[];white=[]
for i,(r,w) in coords.items():
 im=np.array(Image.open(O/f'planter-view-{i}-private.jpg')).astype(float)/255
 for a,b,k in [(r,red,'red'),(w,white,'white')]:
  x0,y0,x1,y1=a;v=im[y0:y1,x0:x1].reshape(-1,3);rr,gg,bb=v.T
  if k=='red':ok=(rr>gg*1.22)&(rr>bb*1.12)&(rr>.13)&(rr<.9)
  else:ok=(v.mean(1)>.40)&((v.max(1)-v.min(1))<.21)
  b.extend(v[ok].tolist())
r={'redSRGB10_50_90':np.quantile(np.array(red),[.1,.5,.9],axis=0).tolist(),'whiteSRGB10_50_90':np.quantile(np.array(white),[.1,.5,.9],axis=0).tolist(),'redSamples':len(red),'whiteSamples':len(white),'limits':'Observed dusk source appearance; ranges from manually bounded blossom and vessel areas with color gates. Not calibrated optical material albedo or precise floral species.'}
(O/'planter-source-palette-public.json').write_text(json.dumps(r,indent=2));print(r)

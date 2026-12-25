"""Historical source color evidence for a physical alternate nighttime
lighting candidate. Color ratios only; exposure/tone mapping unknown,
no absolute lighting intensity or exact present-day sequence inferred."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/south-finance-981/commons-995');im=Image.open(p/'night-2018-peter-k-burian.jpg').convert('RGB');A=np.asarray(im,float)/255;Y=A@np.array([.2126,.7152,.0722])
roi={'whiteCrownArches':[(73,163,213,237),(31,268,94,328),(195,232,258,285)],'goldCrownBulb':[(132,70,172,105)],'warmLowerFacade':[(68,995,300,1090)]}
rows={};out=im.copy();dr=ImageDraw.Draw(out)
for k,rects in roi.items():
 values=[]
 for x0,y0,x1,y1 in rects:
  c=A[y0:y1,x0:x1];y=Y[y0:y1,x0:x1];good=(y>np.quantile(y,.90))&(y<.99)
  v=c[good]
  if len(v):values.extend(v)
  dr.rectangle((x0,y0,x1,y1),outline='#30f8ed' if k=='whiteCrownArches' else '#f8d740',width=2)
 v=np.asarray(values);lin=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4);med=np.median(lin,axis=0);chrom=med/max(med.max(),1e-9);rows[k]={'pixelCount':len(v),'linearRelativeColorRGB':chrom.tolist(),'medianSourceRGB':np.median(v,axis=0).tolist(),'limits':'Selected bright source pixels, not calibrated intensity.'}
out.save(p/'lighting-profile-995-annotated-private.jpg',quality=95);rep={'source':'Peter K Burian 2018, CC BY 4.0 (see attribution)', 'observedBrightRegions':rows,'limits':'Historical photograph from opposite bank; same crown geometry, not proof of 2026 light control state. Color relative only; use locally physically placed lights and modeled arch accents, not photo pasted to wrong facade.'};(p/'lighting-995-public.json').write_text(json.dumps(rep,indent=2));print(rep)

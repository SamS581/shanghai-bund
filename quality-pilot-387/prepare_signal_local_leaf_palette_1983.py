"""Extract source-supported local mature canopy color distributions from
training panoramas only; mask by conservatively marked foliage polygons
and chromaticity. No source capture derivatives in public output."""
import numpy as np,cv2,json
from pathlib import Path
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
# Conservative foliage interiors in quarter-size images; avoid architecture,
# orange lamps and open sky. Exact marks are private input to the analysis.
polys={int(k):v for k,v in json.load(open(O/'local-leaf-palette-marks-private.json')).items()}
res=[];allp=[]
for i,pp in polys.items():
 im=cv2.cvtColor(cv2.imread(str(O/f'local-canopy-source{i}-private.jpg')),cv2.COLOR_BGR2RGB)
 m=np.zeros(im.shape[:2],np.uint8);cv2.fillPoly(m,[np.int32(p)*4 for p in pp],1);a=im.astype(float);lum=a@np.array([.2126,.7152,.0722]);mx=a.max(2);mn=a.min(2);r,g,b=a[:,:,0],a[:,:,1],a[:,:,2]
 # Broad-leaf olive and green. Very bright orange bulbs, asphalt and
 # white building holes excluded. Do not exclude low-lit green leaves.
 ok=(m>0)&(g>r*.96)&(g>b*1.13)&((mx-mn)/(mx+1)>.11)&(lum>7)&(lum<140)
 p=a[ok];assert len(p)>1000
 allp.append(p);res.append({'row':i,'samples':int(len(p)),'rgbPercentiles':np.quantile(p,[.10,.5,.9],axis=0).tolist()})
p=np.concatenate(allp);vals=np.quantile(p,[.1,.25,.5,.75,.9],axis=0)
print('source palette',vals,len(p))
lin=np.where(p/255<=.04045,p/255/12.92,((p/255+.055)/1.055)**2.4)
L=lin@np.array([.2126,.7152,.0722]);print('linear source lum',np.quantile(L,[.1,.5,.9]))
(O/'local-leaf-palette-public.json').write_text(json.dumps({'limits':'Six training source foliage interior polygons, color-gated only. Captured dusk radiance is not surface reflectance; variation used to bound inferred physically shaded material.','sourceSamples':int(len(p)),'rgbPercentiles':vals.tolist(),'linearLuminancePercentiles':np.quantile(L,[.1,.5,.9]).tolist(),'perSource':res},indent=2))
(O/'local-leaf-palette-marks-private.json').write_text(json.dumps(polys))

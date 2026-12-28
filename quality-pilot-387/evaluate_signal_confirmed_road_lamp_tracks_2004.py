"""Independent local-reserve luminous-head alignment. Predetermined 9px
search region; no fit to reserve and no claim of real fixture photometry."""
import cv2,numpy as np,json
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');D=json.loads((R/'northern-road-lamp-refined-private.json').read_text());rep={}
for k in ('head11','head28'):
 p=np.array(D[k]['point']);rows=[]
 for i in (52,53):
  im=cv2.resize(cv2.imread(str(R/f'northern-lawn-landward-reserve{i}-private.jpg')),(1500,1125));v=(p-Q['C'][i])@Q['A'].T;uv=v[:2]/v[2]*Q['K'][0,0]+Q['K'][:2,2];x,y=np.rint(uv).astype(int)
  if not 10<x<1490 or not 10<y<1115:continue
  b,g,r=cv2.split(im[y-9:y+10,x-9:x+10]);mask=(r>200)&(g>90)&(r.astype('int16')-b.astype('int16')>34);ys,xs=np.where(mask);c=None
  if len(xs)>=3:
   w=(r[ys,xs].astype(float)-190)**2;point=np.array([x-9+np.average(xs,weights=w),y-9+np.average(ys,weights=w)]);c=float(np.linalg.norm(uv-point))
  rows.append({'localReserve':i,'validWarmPixels':len(xs),'independentWeightedCentroidErrorPx':c})
 rep[k]=rows
print(json.dumps(rep,indent=2));(R/'northern-road-lamp-reserve-alignment-public.json').write_text(json.dumps({'limits':'Training source54–56 only, independent local reserves52/53 scored; manually confirmed fixture head, weighted bright neighborhood not exact geometry or photometric calibration.','heads':rep},indent=2))

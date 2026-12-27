"""Compare true fixed held-out silhouette region and whole crops, actual renders only."""
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter,binary_opening,binary_closing
import numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-south-guangming-1768';O=J/'signal-guangming-corrected-shaft-1788';a=json.load(open(O/'shaft-render-public.json'));crop=a['cropXYXY'];W,H=crop[2]-crop[0],crop[3]-crop[1];res=a['localReserves'];out={'limits':'All three wholly withheld source crops; static shaft fixed mask from observed silhouette at y310–430 before candidate selection. Whole crop includes crown/adjacent building. No claim visual realism from numeric metric alone.','rows':[]}
im=Image.new('RGB',(4*W,3*(H+24)));dr=ImageDraw.Draw(im)
for k,i in enumerate(res):
 ref=Image.open(D/f'source{i}-guangming-private.jpg').convert('RGB').crop(tuple(crop));v=np.asarray(ref,float)/255;sky=(v[:,:,2]-v[:,:,0]>.08)&(v[:,:,2]-v[:,:,1]>.025)&(v[:,:,0]>.35)&(v[:,:,2]>.55)
 mask=np.zeros((H,W),bool)
 for y in range(310-crop[1],431-crop[1]):
  z=binary_closing(binary_opening(~sky[y],np.ones(4)),np.ones(10));ii=np.flatnonzero(z)
  if len(ii)>10:mask[y,ii[0]:ii[-1]+1]=True
 row={'reserve':i,'maskPixels':int(mask.sum()),'variants':{}}
 for j,label in enumerate(['reference','baseline','physical','atlas']):
  if label=='reference':pic=ref
  elif (O/f'{i}-{label}.png').exists():pic=Image.open(O/f'{i}-{label}.png').convert('RGB')
  else:continue
  dr.text((j*W+4,k*(H+24)+4),f'{i} {label}',fill='white');im.paste(pic,(j*W,k*(H+24)+24))
  if j:
   q=np.asarray(pic,float)/255;raw=np.abs(q-v);broad=np.abs(gaussian_filter(q,(2,2,0))-gaussian_filter(v,(2,2,0)));row['variants'][label]={'wholeRawMAE':float(raw.mean()),'shaftRawMAE':float(raw[mask].mean()),'shaftBroadMAE':float(broad[mask].mean())}
 out['rows'].append(row)
(O/'shaft-evaluation-public.json').write_text(json.dumps(out,indent=2));im.save(O/'shaft-comparison-private.jpg',quality=94);print(json.dumps(out,indent=2))

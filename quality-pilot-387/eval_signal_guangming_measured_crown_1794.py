"""Fixed held-out photo comparison of provisional and measured crown renders."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.ndimage import gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-south-guangming-1768';O=J/'signal-guangming-measured-crown-1794';P=J/'signal-guangming-crown-1791';S=J/'signal-guangming-corrected-shaft-1788';a=json.load(open(O/'measured-crown-render-public.json'));crop=a['cropXYXY'];res=a['localReserves'];common=[390,180,710,695];roof=[390,130,710,300];out={'limits':'Common-crop actual image comparisons on the same three withheld cameras; body/crown regions are fixed source coordinates. Original model crop smaller than new. Crown comparison uses provisional 1791 as baseline; visual shape plus image error, not a lifelike claim.','rows':[]}
W=320;H=625;im=Image.new('RGB',(4*W,3*(H+24)));dr=ImageDraw.Draw(im)
for k,i in enumerate(res):
 src=Image.open(D/f'source{i}-guangming-private.jpg').convert('RGB');row={'reserve':i,'variants':{}}
 datasets=[('source',src,(0,0)),('old crown + correction',Image.open(P/f'{i}-physical.png').convert('RGB'),(390,130)),('measured physical',Image.open(O/f'{i}-physical.png').convert('RGB'),(390,100))]
 if (O/f'{i}-atlas.png').exists():datasets.append(('measured photo surface',Image.open(O/f'{i}-atlas.png').convert('RGB'),(390,100)))
 for j,(label,pic,off) in enumerate(datasets):
  dr.text((j*W+4,k*(H+24)+4),f'{i} {label}',fill='white');box=(390-off[0],130-off[1],710-off[0],755-off[1]);im.paste(pic.crop(box),(j*W,k*(H+24)+24))
  if j:
   vals={}
   for key,box in [('common',common),('roof',roof)]:
    q=np.asarray(pic.crop((box[0]-off[0],box[1]-off[1],box[2]-off[0],box[3]-off[1])),float)/255;v=np.asarray(src.crop(tuple(box)),float)/255;vals[key+'RawMAE']=float(np.abs(q-v).mean());vals[key+'BroadMAE']=float(np.abs(gaussian_filter(q,(2,2,0))-gaussian_filter(v,(2,2,0))).mean())
   row['variants'][label]=vals
 # Old original shape exact common crop only.
 v=np.asarray(src.crop(tuple(common)),float)/255;q=np.asarray(Image.open(S/f'{i}-baseline.png').convert('RGB'),float)/255
 row['variants']['original generic']={'commonRawMAE':float(np.abs(q-v).mean()),'commonBroadMAE':float(np.abs(gaussian_filter(q,(2,2,0))-gaussian_filter(v,(2,2,0))).mean())};out['rows'].append(row)
(O/'measured-crown-evaluation-public.json').write_text(json.dumps(out,indent=2));im.save(O/'measured-crown-comparison-private.jpg',quality=95);print(json.dumps(out,indent=2))

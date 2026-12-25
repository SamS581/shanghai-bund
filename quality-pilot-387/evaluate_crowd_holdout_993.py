"""Compare anonymous person mask coverage of fixed world-projected walk ROI.
A count/accuracy claim would be invalid because positions and time differ."""
import json,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');d=p/'route-crowd-993-actual';s=p/'route-crowd-990';Q=json.load(open(s/'crowd-holdouts-993-private.json'));out=Image.new('RGB',(1920,2*344),'#222');g=ImageDraw.Draw(out);rows=[]
for j,q in enumerate(Q):
 k=q['key'];M=np.asarray(Image.open(s/(k+'-roi-993-private.png')))>0;ref=Image.open(s/(k+'-native-993-private.png')).convert('RGB');out.paste(ref,(0,j*344+24));g.text((5,j*344+4),k+' actual independent source',fill='white')
 row={'view':k,'sourceOccupancy':q['sourceOccupancy'],'roiPixels':int(M.sum())}
 for i,v in enumerate(['base','candidate']):
  im=Image.open(d/(k+'-'+v+'-oidn.png')).convert('RGB');out.paste(im,((i+1)*640,j*344+24));g.text(((i+1)*640+5,j*344+4),v+' actual render',fill='white')
  a=np.load(d/(k+'-'+v)/'crowd-id-exact.npy');assert a.shape==M.shape;mask=np.abs(a-991)<.01;assert mask.sum()>30,(k,v,'no visible crowd index')
  row[v+'Occupancy']=float(mask[M].mean());row[v+'AbsoluteOccupancyError']=float(abs(mask[M].mean()-q['sourceOccupancy']))
  Image.fromarray(mask.astype('u1')*255).save(d/(k+'-'+v+'-crowd-mask.png'))
 rows.append(row)
out.save(d/'comparison-proof-private.jpg',quality=95);(d/'evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Whole-photo heldout source person labels and actual rendered object IDs in same projected conservative volume. Aggregate density only, dynamic and exact people intentionally not reproduced.'},indent=2));print(rows)

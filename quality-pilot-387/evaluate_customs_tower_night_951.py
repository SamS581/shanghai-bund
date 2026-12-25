"""Actual corrected camera upper region comparison; old photo color state
differs, so report structural contrast and pixel MAE as diagnostics only.
Separate same eye-height baseline/new view with no photo ground truth."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.ndimage import binary_erosion
p=Path('quality-pilot-387');d=p/'customs-tower-night-951-actual';b=p/'customs-night-flanks-913-actual';ref=Image.open(b/'north-reserve-source-private.png').convert('RGB')
W,H=ref.size;grid=Image.new('RGB',(3*W,2*(H+40)),'#222');g=ImageDraw.Draw(grid);A=[]
for i,(name,f) in enumerate([('Independent historical photo',b/'north-reserve-source-private.png'),('Earlier physical render',d/'north-reserve-base-oidn.png'),('High-detail upper tower',d/'north-reserve-new-oidn.png')]):
 im=Image.open(f).convert('RGB');grid.paste(im,(i*W,0));g.text((i*W+8,H+8),name,fill='white');A.append(np.asarray(im,dtype='f4')/255)
for i,name in enumerate(['base','new']):
 im=Image.open(d/('eye-'+name+'-oidn.png')).convert('RGB');grid.paste(im,(i*W,H+40));g.text((i*W+8,2*H+48),'Actual eye-height '+name,fill='white')
# Fixed source upper structure, exclude old black lower camera issue.
polys={'clock':[(269,113),(308,101),(366,113),(367,188),(307,176),(264,191)],'shaft':[(257,206),(302,188),(379,201),(378,260),(302,251),(254,267)],'lantern':[(293,37),(319,28),(339,37),(341,73),(347,82),(348,99),(281,105),(282,81)]}
rows={}
for key,poly in polys.items():
 I=Image.new('L',(W,H));ImageDraw.Draw(I).polygon(poly,fill=255);m=binary_erosion(np.asarray(I)>0,iterations=2);Image.fromarray(m.astype('u1')*255).save(d/(key+'-mask.png'));a=np.abs(A[1]-A[0])[m].mean();c=np.abs(A[2]-A[0])[m].mean();Y=[(x@np.array([.2126,.7152,.0722]))[m] for x in A]
 rows[key]={'sourcePixels':int(m.sum()),'oldMAE':float(a),'newMAE':float(c),'reductionPct':float(100*(1-c/a)),'sourceLumaStd':float(np.std(Y[0])),'oldLumaStd':float(np.std(Y[1])),'newLumaStd':float(np.std(Y[2]))}
grid.save(d/'comparison-proof.jpg',quality=95);(d/'evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual physically refit camera upper region, historical lighting/photo differs. Prior source controls used for camera geometry only. Eye-pair qualitative, no matched reference. Inspect for residual occlusions before selecting.'},indent=2));print(rows)

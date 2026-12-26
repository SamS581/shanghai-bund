"""Native actual fixed ground crop comparison of old selected material,
original-resolution relative grain and bounded dark/light contrast. Report
pixel RGB error AND source high-frequency luminance deviation in separate
slab interiors. No synthesized source color/metric tuning."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104/original-granite-1336');r=p/'refs-1340';d=p/'actual-1340';rows=[];proof=Image.new('RGB',(1600,900),'#222');dr=ImageDraw.Draw(proof)
def grain(A,mask):
 L=A@np.array([.2126,.7152,.0722]);sm=cv2.GaussianBlur(L,(0,0),2.0);rel=L/np.maximum(sm,.08)-1;M=cv2.erode(mask.astype('u1'),np.ones((11,11),'u1'))>0;return float(np.std(rel[M]))
for i,q in enumerate(json.load(open(r/'refs-private.json'))):
 k=q['case'];fs=[r/(k+'-ref.png')]+[d/(k+'-'+v+'-oidn.png') for v in ['base','grain','contrast']]
 if not all(f.exists() for f in fs):continue
 ims=[Image.open(f).convert('RGB') for f in fs];W,H=ims[0].size;assert all(abs(im.width-W)<=1 and abs(im.height-H)<=1 for im in ims);w=min(im.width for im in ims);h=min(im.height for im in ims);A=[np.asarray(im.crop((0,0,w,h)),'f4')/255 for im in ims];row={'case':k,'regions':{}}
 for n in ['whole','light','dark']:
  M=np.asarray(Image.open(r/(k+'-'+n+'-mask.png')))[:h,:w]>0;refgrain=grain(A[0],M);row['regions'][n]={'pixels':int(M.sum()),'sourceRelativeHighpassRMS':refgrain,'variants':{v:{'MAE':float(abs(z[M]-A[0][M]).mean()),'relativeHighpassRMS':grain(z,M),'grainRMSAbsDeviation':abs(grain(z,M)-refgrain),'regionRGBMean':z[M].mean(0).tolist()} for v,z in zip(['base','grain','contrast'],A[1:])}}
 for j,im in enumerate(ims):
  # Equal-size magnified near foreground crop makes stone detail visible.
  im.thumbnail((400,370));proof.paste(im,(400*j,420*i));dr.text((400*j+3,420*i+370),k+' '+['native source','old grain','original source grain','grain + bounded contrast'][j],fill='white')
 rows.append(row);print(row,flush=True)
proof.save(d/'comparison-1340-private.jpg',quality=94);(d/'evaluation-1340-public.json').write_text(json.dumps({'rows':rows,'limits':'Same actual source crop projection and static ground masks. Relative texture style and contrast, not exact slab photogrammetry. Novel walking frames reviewed separately.'},indent=2))

"""Compare two source-prepared far-bank alpha supports in the same physical
height interval. This is source reconstruction coverage, NOT actual image
quality, photorealism, measured water plane or independent held-out render."""
from pathlib import Path
from PIL import Image,ImageDraw
import json,numpy as np
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
stems=['original-corridor-middle-far-skyline','original-corridor-middle-far-bank-skyline-v2']
out=[];sheet=Image.new('RGB',(1100,1060),'#222');draw=ImageDraw.Draw(sheet)
for i,stem in enumerate(stems):
 d=json.load(open(R/(stem+'-prep-private.json')));v=np.asarray(d['vertices']).reshape(-1,2,3)
 mask=Image.open(R/(stem+'-mask-private.png')).convert('L');m=np.asarray(mask)>=127;h,w=m.shape
 t=(np.arange(w)+.5)/w;lo=np.interp(t,np.linspace(0,1,len(v)),v[:,0,2]);hi=np.interp(t,np.linspace(0,1,len(v)),v[:,1,2])
 z=lo+(1-(np.arange(h)+.5)/h)[:,None]*(hi-lo)[None,:]
 region=(z>=-8.5)&(z<=30);a=m&region;cols=a.any(0);largest=max([len(x)for x in ''.join('1' if j else '0' for j in cols).split('1')],default=0)
 out.append(dict(variant=stem,commonLowBankVisibleRate=float(a.sum()/region.sum()),columnsWithLowBankSupport=float(cols.mean()),longestUnsupportedRunFraction=largest/w,commonLowHeightIntervalM=[-8.5,30],limits='Source-prepared alpha support in same inferred world height and horizontal interval; not surveyed land/shore line or actual rendered continuity.'))
 rgb=Image.open(R/(stem+'-atlas-private.jpg')).convert('RGB');bg=Image.new('RGB',rgb.size,(40,45,54));composite=Image.composite(rgb,bg,mask);composite.thumbnail((1100,465))
 yy=i*530;draw.text((8,yy+10),('v1 building-only' if i==0 else 'v2 bounded low-bank support')+' — SOURCE PREP, NOT RENDER',fill='white');draw.text((8,yy+28),f"Common low bank visible {out[-1]['commonLowBankVisibleRate']:.1%}; supported columns {cols.mean():.1%}",fill='white')
 sheet.paste(composite,((1100-composite.width)//2,yy+45))
(R/'CP1270-middle-far-bank-prep-coverage-private.json').write_text(json.dumps(out,indent=2));sheet.save(R/'CP1270-middle-far-bank-prep-coverage-private.jpg',quality=94)
print(json.dumps(out))

"""Same two wholly independent actual renders. Evaluate measured side flanks
in fixed reference masks, not chosen from candidate image."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
p=Path('quality-pilot-387');d=p/'hsbc-measured-dome-624-actual';r=p/'west-landmarks-holdout-483';rows=[]
# Ref-fixed flank interiors away from portico and source-dependent sky.
regions=[[(125,278,266,349),(360,278,505,349)],[(180,282,306,333),(377,289,459,333)]]
o=Image.new('RGB',(1050,600),'#222');dr=ImageDraw.Draw(o)
for i,rects in enumerate(regions):
 k=f'hsbc-{i}';files=[r/(k+'-ref.png'),d/'column654'/(k+'-dusk-oidn.png'),d/'facade657'/(k+'-dusk-oidn.png')];A=[np.asarray(Image.open(f).convert('RGB'),dtype='f4')/255 for f in files];M=np.asarray(Image.open(r/(k+'-mask.png')).convert('L'))>127;Q=np.zeros(M.shape,bool)
 for x,y,X,Y in rects:Q[y:Y,x:X]=True
 for label,q in [('fixedFlankROI',Q),('actualArchitectureFlanks',Q&M),('wholeArchitectureMask',M)]:
  e=[float(np.abs(a[q]-A[0][q]).mean()) for a in A[1:]];rows.append(dict(case=k,region=label,pixels=int(q.sum()),baselineRGBMAE=e[0],candidateRGBMAE=e[1],relativeReduction=1-e[1]/e[0]))
 for j,(f,label) in enumerate(zip(files,['Independent reference','Measured portico; old wall','Native facade, measured plane'])):
  im=Image.open(f).convert('RGB').crop((110 if i==0 else 160,230,512 if i==0 else 480,390));im.thumbnail((350,270));o.paste(im,(j*350+(350-im.width)//2,i*300+25));dr.text((j*350+5,i*300+5),label,fill='white')
o.save(d/'facade657-heldout-comparison-private.jpg',quality=95);(d/'facade657-evaluation-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual same-camera wholly withheld photos; fixed reference flank regions and predeclared architecture mask. New masonry geometry inferred from measured plane; no whole scene lifelike claim.'},indent=2));print(json.dumps(rows,indent=2))

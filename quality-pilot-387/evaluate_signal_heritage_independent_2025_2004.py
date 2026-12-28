"""Independent 2025 visual source, approximate fitted camera only.
Pixels evaluate fixed unobstructed historic facade subregions; not a survey."""
from pathlib import Path
from PIL import Image
import numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');P=R/'heritage-night-public-references';w,h=900,600
def im(f):return np.array(Image.open(f).convert('RGB').resize((w,h)),np.float32)/255
source=im(P/'bund-2025-jourdier.jpg');before=im(R/'heritage-independent-2025-prior-actual-private.png')
boxes={'hsbcVisibleDomeBase':(2,325,63,385),'customsUpperBody':(183,312,225,337),'customsLowerFacade':(203,405,277,467)}
out={}
for tag in ('facades','facades-balanced'):
 p=R/f'heritage-independent-2025-{tag}-actual-private.png'
 if not p.exists():continue
 after=im(p);out[tag]={}
 for k,box in boxes.items():
  x,y,x1,y1=np.round(np.array(box)*[w/1100,h/733,w/1100,h/733]).astype(int);M=source[y:y1,x:x1]
  out[tag][k]={'pixels':int(M.shape[0]*M.shape[1]),'priorMAE':float(np.abs(before[y:y1,x:x1]-M).mean()),'candidateMAE':float(np.abs(after[y:y1,x:x1]-M).mean())}
print(json.dumps(out,indent=2));(R/'heritage-2025-independent-comparison-private.json').write_text(json.dumps(out,indent=2))

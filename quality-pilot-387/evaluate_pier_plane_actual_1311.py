"""Frozen union mask from both candidate and prior projected physical face.
No heldout source colors used to calibrate or texture candidates."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/pier-plane-audit-1309');d=p/'actual-1311';r=p/'actual-ref-1311';cases=json.load(open(r/'cases-private.json'));rows=[];proof=Image.new('RGB',(1500,len(cases)*520),'#222');dr=ImageDraw.Draw(proof)
for i,q in enumerate(cases):
 k=str(q['index']);fs=[r/q['reference'],d/(k+'-base-oidn.png'),d/(k+'-candidate-oidn.png')]
 if not all(f.exists() for f in fs):continue
 ims=[Image.open(f).convert('RGB') for f in fs];A=[np.array(x,'f4')/255 for x in ims];M=np.array(Image.open(r/q['mask']))>0
 x,y=[float(abs(a[M]-A[0][M]).mean()) for a in A[1:]];z,w=[float(abs(a-A[0]).mean()) for a in A[1:]]
 row={'case':k,'fixedUnionPixels':int(M.sum()),'faceBeforeMAE':x,'faceAfterMAE':y,'relativeImprovementPct':100*(1-y/max(x,1e-8)),'wholeBeforeMAE':z,'wholeAfterMAE':w,'candidateOffsetM':q['predictedOffsetM']};rows.append(row)
 for j,im in enumerate(ims):
  im.thumbnail((500,500));proof.paste(im,(j*500,i*520));dr.text((j*500+3,i*520+500),k+' '+['whole withheld photo','prior physical','candidate offset physical'][j],fill='white')
 print(row,flush=True)
proof.save(d/'comparison-1311-private.jpg',quality=94);(d/'evaluation-1311-public.json').write_text(json.dumps({'rows':rows,'limits':'Same actual camera and static lighting, fixed union masks from geometry with static semantic gate. Not exact lateral novel-view survey, no holdout colors used.'},indent=2))

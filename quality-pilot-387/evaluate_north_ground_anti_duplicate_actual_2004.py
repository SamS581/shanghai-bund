"""Frozen geometry-derived potential ground band metrics. Actual visual gate separate."""
import sys,json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
rows=[int(x) for x in sys.argv[1:]] or [72,85];records=[]
for i in rows:
 src=Image.open(R/f'original-corridor-middle-pudong-{i}-holdout-source-private.jpg').convert('RGB').resize((880,560),Image.Resampling.LANCZOS)
 prior=Image.open(P/f'CP1308-q{i}-actual.png').convert('RGB');candidate=Image.open(P/f'north-ground-q{i}-actual-private.png').convert('RGB')
 a,b,c=[np.asarray(x,dtype=float)/255 for x in (src,prior,candidate)];assert a.shape==b.shape==c.shape==(560,880,3)
 m=np.asarray(Image.open(P/f'north-ground-q{i}-affected-mask-private.png'))>0;assert 1500<m.sum()<4000
 out=dict(row=i,pixels=int(m.sum()),priorMAE=float(abs(a-b)[m].mean()),candidateMAE=float(abs(a-c)[m].mean()),pairChange=float(abs(b-c)[m].mean()),upperScenePairChange=float(abs(b-c)[:190].mean()),wholeFramePairChange=float(abs(b-c).mean()),changedPixelsWithinMask=int((np.max(abs(b-c),axis=-1)[m]>.08).sum()),changedPixelsOutsideMask=int((np.max(abs(b-c),axis=-1)[~m]>.08).sum()))
 out['perViewGate']=bool(out['candidateMAE']<=1.03*out['priorMAE'] and out['upperScenePairChange']<.005)
 records.append(out);print(out)
 # Actual full view plus clean enlarged potential horizon strip, not generated imagery.
 sheet=Image.new('RGB',(1320,355),'#222');dr=ImageDraw.Draw(sheet)
 for j,(im,title) in enumerate(((src,'reserved source'),(prior,'CP1308 actual'),(candidate,'ground-only actual'))):
  x=440*j;sheet.paste(im.resize((440,280)),(x,20));dr.text((x+4,2),f'{i} {title}',fill='white')
  sheet.paste(im.crop((0,292,540,331)).resize((440,32)),(x,310))
 sheet.save(P/f'north-ground-q{i}-actual-comparison-private.jpg',quality=94)
 if len(rows)==1:(P/f'north-ground-q{i}-actual-metrics-private.json').write_text(json.dumps(out,indent=2))
gate=False
if len(records)==2:gate=all(r['perViewGate'] for r in records) and np.mean([r['candidateMAE'] for r in records])<=.95*np.mean([r['priorMAE'] for r in records])
if len(records)==2:(P/'north-ground-paired-actual-metrics-private.json').write_text(json.dumps(dict(views=records,passActualSourceGate=bool(gate),limits='Fixed projected potential affected mask, includes occluded pixels; scene-wide/integrated visual inspection required. Source ground proxy not survey, no building/texture or other scene edits.'),indent=2))

"""Fixed projected mapped-building potential region, no post hoc mask selection."""
import sys,json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
rows=[int(x) for x in sys.argv[1:]] or [72,85];results=[]
for i in rows:
 src=Image.open(R/f'original-corridor-middle-pudong-{i}-holdout-source-private.jpg').convert('RGB').resize((880,560),Image.Resampling.LANCZOS)
 prior=Image.open(P/f'CP1308-q{i}-actual.png').convert('RGB');cand=Image.open(P/f'mapped-building-q{i}-actual-private.png').convert('RGB')
 a,b,c=[np.asarray(x,dtype=float)/255 for x in (src,prior,cand)];assert a.shape==b.shape==c.shape==(560,880,3)
 m=np.asarray(Image.open(P/f'mapped-building-q{i}-affected-mask-private.png'))>0;assert 400<m.sum()<800
 q=dict(row=i,pixels=int(m.sum()),priorMAE=float(abs(a-b)[m].mean()),candidateMAE=float(abs(a-c)[m].mean()),pairChange=float(abs(b-c)[m].mean()),upperScenePairChange=float(abs(b-c)[:190].mean()),wholeFramePairChange=float(abs(b-c).mean()),changedPixelsInsideMask=int((np.max(abs(b-c),axis=-1)[m]>.08).sum()),changedPixelsOutsideMask=int((np.max(abs(b-c),axis=-1)[~m]>.08).sum()))
 q['perViewGate']=bool(q['candidateMAE']<=1.03*q['priorMAE'] and q['upperScenePairChange']<.005)
 results.append(q);print(q)
 y,x=np.where(m);box=(max(0,int(x.min()-45)),max(0,int(y.min()-22)),min(880,int(x.max()+46)),min(560,int(y.max()+23)))
 sheet=Image.new('RGB',(1320,540),'#222');d=ImageDraw.Draw(sheet)
 for k,(im,title) in enumerate(((src,'reserved source'),(prior,'CP1308 actual'),(cand,'mapped building actual'))):
  X=440*k;sheet.paste(im.resize((440,280)),(X,20));d.text((X+4,2),f'{i} {title}',fill='white');crop=im.crop(box);crop.thumbnail((440,220));crop=crop.resize((crop.width*2,crop.height*2),Image.Resampling.NEAREST);sheet.paste(crop,(X,312))
 sheet.save(P/f'mapped-building-q{i}-actual-comparison-private.jpg',quality=94)
 (P/f'mapped-building-q{i}-actual-metrics-private.json').write_text(json.dumps(q,indent=2))
if len(results)==2:
 gate=all(q['perViewGate'] for q in results) and np.mean([q['candidateMAE'] for q in results])<=.90*np.mean([q['priorMAE'] for q in results])
 (P/'mapped-building-paired-actual-metrics-private.json').write_text(json.dumps(dict(views=results,passActualSourceGate=bool(gate),limits='Frozen projected candidate potential region vs actual independent source; actual visual/source coherence and integrated translated views remain separately required.'),indent=2));print('paired gate',gate)

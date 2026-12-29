"""Evaluate physically source-derived fixed projected footing polygons against
actual selected CP1302 source-pose images; no post-hoc mask selection."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-farbank-stone-footing-texture-prep-private.json'));C={q['row']:q for q in json.load(open(R/'original-corridor-middle-pudong-holdout-cameras-private.json'))};A=json.load(open(R/'original-corridor-farbank-stone-footing-native-depth-audit-private.json'));ids=A['passedSpans'];assert ids
B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);S=Image.new('RGB',(1320,600),'#222');dr=ImageDraw.Draw(S);out=[]
for j,i in enumerate((72,85)):
 c=C[i];assert c['part']=='holdout';o=np.asarray(c['cameraLocalM']);M=np.asarray(c['cameraFrame']);project=lambda p:((p-o)@M.T)[:,:2]/((p-o)@M.T)[:,2:3]*c['focalPx']+c['principal']
 src=Image.open(R/f'original-corridor-middle-pudong-{i}-holdout-source-private.jpg').convert('RGB').resize((880,560),Image.Resampling.LANCZOS);prior=Image.open(R/f'original-corridor-middle-water-datum-{i}-water-datum-actual-private.png').convert('RGB');cand=Image.open(R/f'original-corridor-middle-farbank-footing-{i}-actual-private.png').convert('RGB');a,b,q=[np.asarray(p,dtype=float)/255. for p in (src,prior,cand)];assert a.shape==b.shape==q.shape
 r0=[]
 for g in D:
  if g['index']not in ids:continue
  V=np.asarray(g['vertices']);V[:2,2]+=.2 # evaluate visible part above water only
  p=project(V@B)*.8;mask=Image.new('L',(880,560));ImageDraw.Draw(mask).polygon([tuple(t)for t in p],fill=255);m=np.asarray(mask)>0;m=binary_erosion(m,iterations=1);assert m.sum()>40
  r0.append(dict(span=g['index'],pixels=int(m.sum()),priorMAE=float(abs(a-b)[m].mean()),candidateMAE=float(abs(a-q)[m].mean()),pairDelta=float(abs(b-q)[m].mean())))
 # Upper scenery consistency; geometry physically limited to far low band as
 # defined independently. Selection still requires actual visually coherent.
 up=float(abs(b-q)[:190].mean());out.append(dict(row=i,spans=r0,upperScenePairChange=up));print(out[-1],flush=True)
 for k,(im,title)in enumerate(((src,'reserved source'),(prior,'prior actual'),(cand,'footing actual'))):
  x=440*k;y=300*j;S.paste(im.resize((440,280)),(x,y+20));dr.text((x+4,y+2),f'{i} {title}',fill='white')
passed=[]
for idx in ids:
 t=[r for q in out for r in q['spans']if r['span']==idx];assert len(t)==2
 a=np.mean([q['priorMAE']for q in t]);b=np.mean([q['candidateMAE']for q in t]);gate=bool(b<=.95*a and all(q['candidateMAE']<=1.03*q['priorMAE']for q in t) and all(q['upperScenePairChange']<.005 for q in out))
 passed.append(dict(span=idx,meanPriorMAE=float(a),meanCandidateMAE=float(b),passActualSourceGate=gate))
rec=dict(views=out,spans=passed,limits='Fixed projection source band ROI, separate per-span tests, coherent integrated walking visual mandatory. No actual upper-wall or unsupported bank claim.')
(R/'original-corridor-middle-farbank-footing-ab-metrics-private.json').write_text(json.dumps(rec,indent=2));S.save(R/'original-corridor-middle-farbank-footing-ab-comparison-private.jpg',quality=94);print(passed)

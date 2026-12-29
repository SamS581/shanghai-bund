"""Evaluate fixed independent source water region statistics, not phase-match
dynamic waves. Selection gates written before actuals; no holdout fit."""
import numpy as np,json
from pathlib import Path
from scipy.ndimage import gaussian_filter,binary_erosion
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');rows=(72,85);out=[];sheet=Image.new('RGB',(1320,600),'#222');d=ImageDraw.Draw(sheet)
for j,row in enumerate(rows):
 src=Image.open(R/f'original-corridor-middle-pudong-{row}-holdout-source-private.jpg').convert('RGB').resize((880,560),Image.Resampling.LANCZOS);a=np.asarray(src,dtype=float)/255.;b=np.asarray(Image.open(R/f'original-corridor-middle-water-datum-{row}-water-datum-actual-private.png').convert('RGB'),dtype=float)/255.;c=np.asarray(Image.open(R/f'original-corridor-middle-water-conditioned-wave-{row}-actual-private.png').convert('RGB'),dtype=float)/255.;assert a.shape==b.shape==c.shape
 W,H=src.size;x,y=np.meshgrid((np.arange(W)+.5)*1100/W,(np.arange(H)+.5)*700/H);water=(y>=425)&(y<=550);lum=a@np.array([.2126,.7152,.0722]);neutral=water&(np.ptp(a,axis=2)<.12)&(lum>.25)&(lum<.72);neutral=binary_erosion(neutral,iterations=3);assert neutral.sum()>8000
 sky=(y<240);pink=water&(a[:,:,0]-a[:,:,1]>.13)&(a[:,:,2]-a[:,:,1]>.025)
 def metrics(m):
  e0=float(abs(a-b)[m].mean());e1=float(abs(a-c)[m].mean());return dict(pixels=int(m.sum()),priorMAE=e0,candidateMAE=e1,reductionPct=100*(e0-e1)/max(e0,1e-9),priorCandidateMeanRGBChange=float(abs(b-c)[m].mean()))
 def hp(i):
  g=i@np.array([.2126,.7152,.0722]);q=g-gaussian_filter(g,2.0);return float(q[neutral].std())
 def coherent(i):
  g=i@np.array([.2126,.7152,.0722]);q=gaussian_filter(g,1.5)-gaussian_filter(g,6.);return float(q[neutral].std())
 cs,c0,c1=[coherent(i)for i in (a,b,c)];hs,h0,h1=[hp(i)for i in (a,b,c)];out.append(dict(row=row,water=metrics(water),neutralWater=metrics(neutral),pinkReflection=metrics(pink)if pink.sum()>100 else None,upperNonWater=metrics(sky),referenceNeutralHighpassStd=hs,priorNeutralHighpassStd=h0,candidateNeutralHighpassStd=h1,priorHighpassDeviation=abs(h0-hs),candidateHighpassDeviation=abs(h1-hs),referenceCoherentBandStd=cs,priorCoherentBandStd=c0,candidateCoherentBandStd=c1))
 print(out[-1],flush=True)
 for k,(im,label)in enumerate(zip((a,b,c),('reserved source','actual prior','metric-wave actual'))):
  tile=Image.fromarray((im*255).astype('uint8')).resize((440,280));xx=k*440;yy=j*300;sheet.paste(tile,(xx,yy+20));d.text((xx+4,yy+3),f'{row} {label}',fill='white')
p=np.mean([q['priorHighpassDeviation']for q in out]);c=np.mean([q['candidateHighpassDeviation']for q in out]);gate=bool(c<=.90*p and any(q['candidateHighpassDeviation']<q['priorHighpassDeviation']for q in out) and all(q['neutralWater']['candidateMAE']<=1.03*q['neutralWater']['priorMAE']and q['upperNonWater']['priorCandidateMeanRGBChange']<.005 for q in out));rec=dict(views=out,coherentBandDiagnosticOnly=True,meanPriorHighpassDeviation=float(p),meanCandidateHighpassDeviation=float(c),qualifiedSourceGate=gate,limits='Dynamic water phase not reproduced. Fixed neutral-region highpass/error statistics and upper pixel stability, source gate necessary but actual integrated walking visual also mandatory.')
(R/'original-corridor-middle-water-conditioned-wave-ab-metrics-private.json').write_text(json.dumps(rec,indent=2));sheet.save(R/'original-corridor-middle-water-conditioned-wave-ab-comparison-private.jpg',quality=94);print('source gate',gate,flush=True)

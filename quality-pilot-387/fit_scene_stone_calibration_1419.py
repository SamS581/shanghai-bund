"""Robust actual-on-scene stone color correction from training only.
Inverse rendered swatch transfer yields bounded diffuse albedo multiplier.
Hold dark palette fixed unless independently observed class is clear in
multiple fit cameras; this light-only pass deliberately retains it.
Train reserve not used in fit. Actual whole appearance validation later.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104');d=p/'day-coverage-1342/sfm-1349/scene-stone-calibration-1419';a=d/'actual';Q=json.load(open(d/'cases-1419-private.json'));S=json.load(open(p/'original-granite-1336/swatch-1392/albedo-1392-public.json'));assert S['qualifiedIndependentColoredSwatches']
I=np.asarray([r['linearBaseColor'] for r in S['rows'] if r['role']=='fit']);O=np.asarray([r['renderedSRGB'] for r in S['rows'] if r['role']=='fit']);baseline=np.asarray(S['candidateColors']['light']['candidateLinearAlbedo'])
def inv(c):return np.array([np.interp(c[i],O[:,i],I[:,i]) for i in range(3)])
def load(q,v):
 key=q['case'];R=np.asarray(Image.open(d/(key+'-training-ref-private.png')).convert('RGB'),'f4')/255;A=np.asarray(Image.open(a/(key+'-'+v+'.png')).convert('RGB'),'f4')/255;h=min(R.shape[0],A.shape[0]);w=min(R.shape[1],A.shape[1]);assert abs(R.shape[0]-A.shape[0])<=1 and abs(R.shape[1]-A.shape[1])<=1;return R[:h,:w],A[:h,:w]
def scores(q,v):
 R,A=load(q,v);rows={}
 for k in ('light','dark'):
  M=np.asarray(Image.open(d/(q['case']+'-'+k+'-mask.png')))[:R.shape[0],:R.shape[1]]>0;ref=np.median(R[M],axis=0);render=np.median(A[M],axis=0);rows[k]={'count':int(M.sum()),'refMedianRGB':ref.tolist(),'actualMedianRGB':render.tolist(),'medianColorAbsError':float(abs(ref-render).mean()),'fixedPixelMAE':float(abs(R[M]-A[M]).mean())}
 return rows
fit=[];ratios=[]
for q in Q:
 if q['role']!='fit':continue
 t=scores(q,'swatch');r=t['light'];n=inv(r['refMedianRGB'])/np.maximum(inv(r['actualMedianRGB']),1e-5);ratios.append(n);fit.append({'case':q['case'],'prior':t,'effectiveAlbedoRatio':n.tolist()})
ratios=np.asarray(ratios);ratio=np.median(ratios,axis=0);spread=np.median(abs(ratios-ratio),axis=0);ok=bool(len(ratios)>=3 and np.max(spread)<.35 and np.all((ratio>.77)&(ratio<1.65)));new=baseline*np.clip(ratio,.80,1.55)
rep={'qualifiedTrainFit':ok,'fitCameras':len(fit),'priorLightLinearAlbedo':baseline.tolist(),'fitMedianRatio':ratio.tolist(),'cameraMADRatio':spread.tolist(),'candidateLightLinearAlbedo':new.tolist(),'darkUnchanged':True,'fit':fit,'limits':'Scene-training camera correction only. Inverse isolated response approximates physical local irradiance, capped. Separate train reserve and whole appearance reserve required.'};(d/'trained-albedo-1419-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
if not ok:raise SystemExit(0)
if not all((a/(q['case']+'-trained.png')).exists() for q in Q if q['role']=='reserve'):raise SystemExit(0)
rows=[];proof=[]
for q in Q:
 if q['role']!='reserve':continue
 base=scores(q,'swatch');new=scores(q,'trained');gain=1-new['light']['medianColorAbsError']/max(base['light']['medianColorAbsError'],1e-6)
 rows.append({'case':q['case'],'prior':base,'candidate':new,'lightMedianColorReductionPct':100*gain,'qualified':bool(gain>.10 and new['light']['fixedPixelMAE']<=base['light']['fixedPixelMAE']*1.01 and new['dark']['fixedPixelMAE']<=base['dark']['fixedPixelMAE']+.01)});ref,A=load(q,'swatch');_,B=load(q,'trained');proof.append((q['case'],[Image.fromarray(np.uint8(np.clip(x,0,1)*255+.5)) for x in (ref,A,B)]))
rep2={'qualifiedTrainReserve':bool(len(rows)>=2 and all(r['qualified'] for r in rows)),'rows':rows,'limits':'Actual whole-training-camera reserved comparison, frozen source masks. No whole appearance reserve fitting or selection.'};(d/'train-reserve-1419-public.json').write_text(json.dumps(rep2,indent=2));print(rep2,flush=True)
im=Image.new('RGB',(1440,360*len(proof)),'#222');g=ImageDraw.Draw(im)
for i,(key,images) in enumerate(proof):
 for j,A in enumerate(images):A.thumbnail((480,330));im.paste(A,(j*480,i*360));g.text((j*480+5,i*360+333),key+' '+['actual TRAIN camera reserve','physical swatch prior','trained local irradiation'][j],fill='white')
im.save(d/'actual-training-reserve-1419-private.jpg',quality=94)

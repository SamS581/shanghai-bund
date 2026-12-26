"""Summarize actual calibrated local physical granite test. Fixed whole
appearance-reserve masks and translated walking-eye renders only.
Release decision reported separately; independent source comparison.
"""
from pathlib import Path
from PIL import Image,ImageDraw
import json,numpy as np
p=Path('quality-pilot-387/north-context-1016/active-day-1104/original-granite-1336');d=p/'actual-1385';r=p/'refs-1340';Q=json.load(open(d/'evaluation-1385-public.json'))['rows'];rows=[]
proof=Image.new('RGB',(3*780,2*225),'#20242a');dr=ImageDraw.Draw(proof)
for i,key in enumerate(['held-00','held-03']):
 q=next(q for q in Q if q['case']==key);v={}
 for k,a in q['regions'].items():
  b=a['variants']['base'];c=a['variants']['rect-calibrated'];v[k]={'pixels':a['pixels'],'priorMAE':b['MAE'],'calibratedMAE':c['MAE'],'RGBReductionPct':100*(1-c['MAE']/max(b['MAE'],1e-8)),'priorGrainError':b['grainRMSAbsDeviation'],'calibratedGrainError':c['grainRMSAbsDeviation'],'grainReductionPct':100*(1-c['grainRMSAbsDeviation']/max(b['grainRMSAbsDeviation'],1e-8)) if b['grainRMSAbsDeviation'] is not None and c['grainRMSAbsDeviation'] is not None else None}
 rows.append({'case':key,'regions':v})
 for j,(f,lab) in enumerate([(r/(key+'-ref.png'),'actual independent photo'),(d/(key+'-base-oidn.png'),'previous physical scene'),(d/(key+'-rect-calibrated-oidn.png'),'new physically calibrated stone')]):
  im=Image.open(f).convert('RGB');im.thumbnail((780,200));proof.paste(im,(j*780,i*225));dr.text((j*780+5,i*225+201),key+' | '+lab,fill='white')
proof.save(d/'calibrated-stone-matched-1422-private.jpg',quality=96)
W=Image.new('RGB',(2*960,2*635),'#20242a');g=ImageDraw.Draw(W)
for i,key in enumerate(['walk-north','walk-side']):
 for j,(v,lab) in enumerate([('base','previous physical scene'),('rect-calibrated','new calibrated physical stone')]):
  im=Image.open(d/(key+'-'+v+'-oidn.png')).convert('RGB');im.thumbnail((960,600));W.paste(im,(j*960,i*635));g.text((j*960+5,i*635+603),key+' | '+lab+' | actual translated walking-height render',fill='white')
W.save(d/'calibrated-stone-walking-1422-private.jpg',quality=95)
reg=[q['regions']['whole'] for q in rows];local=[q['regions'].get('local') for q in rows];local=[q for q in local if q];qual=bool(all(q['RGBReductionPct']>0 and q['grainReductionPct']>0 for q in reg))
report={'wholeAppearanceReserveCameras':len(rows),'actualCalibratedWalkingRenders':2,'wholeGroundErrorReductionPct':[q['RGBReductionPct'] for q in reg],'wholeGroundGrainErrorReductionPct':[q['grainReductionPct'] for q in reg],'localGroundErrorReductionPct':[q['RGBReductionPct'] for q in local],'qualifiedBothWholeRGBAndGrain':qual,'rows':rows,'limits':'Two frozen whole-photo daytime reserves (fixed native crop/masks) and two actual translated 1.65m walking-eye views. Physical stone profile, stripe and albedo candidate; not exact joints everywhere, remaining ground patch transitions and broader realism limitations.'};(d/'calibrated-stone-1422-public.json').write_text(json.dumps(report,indent=2));print(report,flush=True)

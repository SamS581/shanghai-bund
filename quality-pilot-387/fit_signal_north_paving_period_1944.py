"""Estimate periodic dark band pattern from training source rays at distinct stations.
Individual bands don't overlap across views; measure repeated pitch and phase, not each band surveyed.
"""
import json,numpy as np
from pathlib import Path
O=Path('quality-pilot-387/journey-expansion-1493/signal-north-pavement-audit-1943');r=json.load(open(O/'north-paving-band-fit-public.json'))
q=[x for x in r['rows']if x['crossSpanM']>2.5 and abs(x['slopeSouthPerAcross'])<.15 and x['medianResidualM']<.5]
x=np.array([a['southInterceptM']for a in q]);p=np.arange(4.25,5.51,.005)
best=None
for k in p:
 idx=np.round(x/k);A=np.stack([idx,np.ones(len(x))],1);fit=np.linalg.lstsq(A,x,rcond=None)[0];e=x-A@fit
 if not 4.3<fit[0]<5.4:continue
 score=float(np.median(abs(e))+.15*np.max(abs(e))+.05*abs(fit[0]-4.8))
 if best is None or score<best[0]:best=(score,fit,idx,e)
assert best is not None,len(q)
_,fit,idx,e=best
checks=[]
for row in sorted({a['row']for a in q}):
 ids=np.array([a['row']!=row for a in q]);A=np.stack([idx,np.ones(len(x))],1);ff=np.linalg.lstsq(A[ids],x[ids],rcond=None)[0];checks.append({'heldOutTrainingStation':row,'predictedMedianResidualM':float(np.median(abs(x[~ids]-A[~ids]@ff)))})
out={'limits':'Repeated dark band centers projected on existing upper path from distinct training views. Periodic pattern hypothesis, individual bands not cross-view matched/surveyed. 1.2x.61m slabs and dark texture estimated from prior source-ground material. No reserve57 used.','originXZ':r['originXZ'],'alongXZ':r['alongXZ'],'acrossXZ':r['acrossXZ'],'selectedBandPoints':len(q),'trainingRows':sorted({a['row']for a in q}),'periodM':float(fit[0]),'phaseM':float(fit[1]),'medianCentreResidualM':float(np.median(abs(e))),'maxCentreResidualM':float(np.max(abs(e))),'medianSlopeSouthPerAcross':float(np.median([a['slopeSouthPerAcross']for a in q])),'inferredBandWidthM':.78,'trainingStationCrosschecks':checks}
(O/'north-paving-band-period-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

"""Estimate typical photographed river barge dimensions from waterline
endpoints and a bounded water height. Moving vessel poses are illustrative,
not a static survey triangulation or claimed real-world route."""
import json,numpy as np
from pathlib import Path
p=Path('quality-pilot-387');C={q['label'].split('-train')[0]:q for d in ['stairs-profile-564','stairs-south-565'] for q in json.load(open(p/d/'cases-private.json'))}
obs={'-68.51':([(585,560),(919,559)],[(748,528)]),'-61.62':([(438,558),(778,557)],[(608,528)]),'-55.91':([(338,558),(680,558)],[(510,528)]),'-95.04':([(1036,558),(1379,558)],[(1205,527)]),'-91.32':([(979,558),(1320,557)],[(1150,527)])}
def ray(q,xy):
 return np.c_[(np.array(xy)+.5-q['size']/2)/q['focalPx'],np.ones(len(xy))]@np.array(q['RworldToCamera'])
rows=[]
for k,(xy,deck) in obs.items():
 q=C[k];c=np.array(q['C']);r=ray(q,xy)
 def measure(y):
  P=c+r*((y-c[1])/r[:,1])[:,None];v=P[1]-P[0];t=ray(q,deck)[0];center=P.mean(0);Y=(c+t*((center[0]-c[0])/t[0]))[1]
  return np.linalg.norm(v),center.tolist(),float(Y-y)
 length,center,height=measure(-5.55);lo,_,_=measure(-5.05);hi,_,_=measure(-6.05)
 rows.append({'cameraLabel':k,'lengthM':float(length),'center':center,'aboveWaterHeightM':height,'lengthRangeForWaterHeightPlusMinus50CmM':[float(lo),float(hi)]})
rep={'views':len(rows),'medianLengthM':float(np.median([r['lengthM'] for r in rows])),'medianAboveWaterHeightM':float(np.median([r['aboveWaterHeightM'] for r in rows])),'lengthRangeM':[float(min(r['lengthM'] for r in rows)),float(max(r['lengthM'] for r in rows))],'assumedWaterHeightM':-5.55,'medianSensitivityRangeM':[float(np.median([r['lengthRangeForWaterHeightPlusMinus50CmM'][0] for r in rows])),float(np.median([r['lengthRangeForWaterHeightPlusMinus50CmM'][1] for r in rows]))],'limits':'Photographed moving vessel waterline backprojected to assumed physical water plane, each image independently. No stationary multi-view fit, no precise true vessel dimension or route; width/deck details inferred.'}
(p/'barge-566-measurement-public.json').write_text(json.dumps(rep,indent=2));(p/'barge-566-measurement-private.json').write_text(json.dumps(rows,indent=2));print(rep)

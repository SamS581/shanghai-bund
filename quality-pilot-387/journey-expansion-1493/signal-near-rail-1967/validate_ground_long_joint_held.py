"""Only independently qualified long line family; transverse joint family rejected.
Frozen physical lines and held thresholds, no refit or phase shift."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');F=json.load(open('CP1371-ground-joint-lines-frozen-train-private.json'));Q=F['rules'];assert not F['passTrain']and F['summary']['long']['qualifiedLines']>=Q['minimumLongLines']and F['summary']['cross']['qualifiedLines']<Q['minimumCrossLines']
H=np.load('CP1371-ground-joint-holdout-private.npz');V=H['world'];A=H['highpass'];rows=H['rows'];bands=json.load(open(R/'original-corridor-middle-paving-continuous-band-fit-private.json'))['selected'];allowed=np.ones(V.shape[:2],bool)
for q in bands:
 z=V[:,:,:2]@q['normal'];lo,hi=sorted(q['edgeOffsets']);allowed&=~((z>lo-.20)&(z<hi+.20))
lines=[q for q in F['lines']if q['family']=='long'and q['qualified']];results=[]
for n,row in enumerate(rows):
 a=A[n];scores=[];per=[]
 for q in lines:
  signed=V[:,:,:2]@q['normal']-q['offset'];x=[];proof=[]
  for i in range(5,len(V)-5,5):
   j=int(np.argmin(abs(signed[i])));near=float(abs(signed[i,j]))
   if not(5<=j<len(V[i])-5 and near<.02 and allowed[i,j]and np.isfinite(a[i,j-4:j+5]).all()):continue
   # Source control exactly at fixed line center, no search on held texture.
   b=float(a[i,j]-(a[i,j-4]+a[i,j+4])/2);x.append(b);proof.append([i,j,b])
  scores.extend(x);per.append(dict(index=q['index'],samples=len(x),medianContrast=float(np.median(x))if x else None,negativeFraction=float(np.mean(np.array(x)<0))if x else None,observations=proof))
 x=np.array(scores);res=dict(row=int(row),samples=len(x),medianContrast=float(np.median(x))if len(x)else None,negativeFraction=float(np.mean(x<0))if len(x)else None,perLine=per,passHeld=bool(len(x)>=Q['minimumHeldPointsPerFamily']and np.mean(x<0)>=Q['minimumHeldNegativeFraction']and np.median(x)<=-Q['minimumHeldMedianContrast']));results.append(res);print({k:v for k,v in res.items()if k!='perLine'})
out=dict(longQualifiedTrain=len(lines),shortCrossRejected=True,held=results,passLongHeld=sum(x['passHeld']for x in results)>=Q['minimumHeldWholeViews'],limits='Actual dark seam appearance at frozen geometry in held photos. Source relative contrast not physical grout width/depth, albedo or roughness measurement.')
Path('CP1371-ground-long-joint-held-private.json').write_text(json.dumps(out,indent=2));print('LONG HELD PASS',out['passLongHeld'])

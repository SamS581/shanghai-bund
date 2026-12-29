"""Compare actual CP1293 selected integrated walking view and water datum
experiment with matching geometry/materials/lighting and fictional visitors."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');p=json.load(open(R/'original-corridor-middle-integrated-selected-audit-private.json'));q=json.load(open(R/'original-corridor-middle-integrated-water-datum-audit-private.json'));target=('fourth',45,'river');match=lambda o:(o['region'],o['row'],o['heading'])==target
a=next(v for v in p['views']if match(v));b=next(v for v in q['views']if match(v));assert a==b
layersEqual=all(v==q['layers'][k]for k,v in p['layers'].items())
assert set(q['layers'])==set(p['layers'])|{'sourceWaterDatum'} and layersEqual
assert a['eyeHeightM']==1.65 and a['groundRayDeviationM']==0 and a['forwardBackwardCenterClear'] and q['layers']['sourceWaterDatum']['geometryAuditPass']
prior=Image.open(R/'original-corridor-middle-integrated-selected-fourth-45-river-actual-private.png').convert('RGB');cand=Image.open(R/'original-corridor-middle-integrated-water-datum-fourth-45-river-actual-private.png').convert('RGB');A=np.asarray(prior,dtype=float)/255.;B=np.asarray(cand,dtype=float)/255.;assert A.shape==B.shape==(512,768,3)
y=np.indices(A.shape[:2])[0];delta=abs(A-B);upper=float(delta[y<150].mean());lower=float(delta[y>350].mean());gate=upper<.005 and lower<.01
res=dict(sameExactPriorSceneLayers=layersEqual,sameScopeAndWalkArguments=a==b,referenceViewer=a,priorCrowd=q['layers']['crowd']['placed'],priorFootResidualM=q['layers']['crowd']['footResidualMaxM'],priorCenterForwardClear=q['layers']['crowd']['centerForwardClear'],upperMeanPairChange=upper,lowerMeanPairChange=lower,wholeImageMeanPairChange=float(delta.mean()),sourceGatedPhysicalWaterPlaneM=q['layers']['sourceWaterDatum']['conditionalDatumM'],integratedNonWaterStabilityGate=gate,limits='Same deterministic CP1293 fixed walking pose and scene layers; only water geometry changed. Visual shoreline/coherence acceptance requires inspection; no moving visitors or untested lighting modes.')
(R/'original-corridor-middle-integrated-water-datum-evaluation-private.json').write_text(json.dumps(res,indent=2));S=Image.new('RGB',(1536,534),'#222');d=ImageDraw.Draw(S);S.paste(prior,(0,22));S.paste(cand,(768,22));d.text((5,4),'CP1293 actual prior',fill='white');d.text((773,4),'actual conditionally corrected water plane',fill='white');S.save(R/'original-corridor-middle-integrated-water-datum-comparison-private.jpg',quality=94);print(res)

import numpy as np,json
from pathlib import Path
O=Path(__file__).resolve().parent
pred=json.load(open(O/'bench-reserve-projected-private.json'))
# Exterior corner clicks where visible. 82 one reliably exposed far end, others occluded; 97 rail obscures most.
obs={'82':{'outer_far_end_top':[537.,387.]},'87':{'outer_far_end_top':[547.,329.],'outer_elbow_top':[622.,371.],'outer_short_tip_top':[654.,361.]},'92':{'outer_elbow_top':[584.,376.],'outer_short_tip_top':[632.,379.]}}
rows=[]
for i,p in obs.items():
 delta=np.array([np.array(x)-pred[i][k]for k,x in p.items()]);dist=np.linalg.norm(delta,axis=1);shift=np.median(delta,axis=0);shape=np.linalg.norm(delta-shift,axis=1)
 rows.append({'viewIndex':int(i),'visibleMeasuredCorners':len(p),'rawMedianPx':float(np.median(dist)),'observedCommonImageShiftXY':shift.tolist(),'translationRemovedShapeMedianPx':float(np.median(shape))if len(p)>1 else None})
 print(rows[-1])
report={'wholePhotoAppearanceReserves':rows,'rawMedianAcrossAllPixels':float(np.median(np.concatenate([np.linalg.norm(np.array([np.array(x)-pred[i][k]for k,x in p.items()]),axis=1)for i,p in obs.items()]))),'focalPixels':850,'sourceCropResolution':[1080,720],'limits':'Reserved registered poses unrefined; heldout absolute image projection residual includes camera pose mismatch. Translation-removed diagnostic quantifies shape agreement only, not independent placement. Reserve82 far corner exposed, one point; reserve97 occluded by rail and not scored. Bench has not been shifted using reserve evidence.'}
(O/'bench-reserve-validation-public.json').write_text(json.dumps(report,indent=2));(O/'bench-reserve-validation-private.json').write_text(json.dumps(obs,indent=2))

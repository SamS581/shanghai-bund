import json,numpy as np
from pathlib import Path
O=Path(__file__).resolve().parent
p=json.load(open(O/'planter-whole-projection-private.json'))
# Visible red mound center clicks only; trees and temporary people block some in farther views.
obs={'87':{0:[547,349],1:[515,347],2:[483,346],3:[450,344]},'92':{0:[572,328],1:[532,326],2:[493,321],3:[449,317]},'97':{0:[606,322],1:[568,311],2:[534,303],3:[502,292],4:[472,284],5:[441,276],6:[413,267],7:[387,261]}}
rows=[]
for i,r in obs.items():
 e=np.array([np.array(v)-p[i][k]for k,v in r.items()]);offset=np.median(e,axis=0);rows.append({'reserveIndex':int(i),'manualVisibleCenters':len(r),'rawMedianPx':float(np.median(np.linalg.norm(e,axis=1))),'translationRemovedDiagnosticPx':float(np.median(np.linalg.norm(e-offset,axis=1))),'medianImageOffsetXY':offset.tolist()})
 print(rows[-1])
(O/'whole-planter-validation-public.json').write_text(json.dumps({'checks':rows,'focalPx':1100,'cropSizePx':[1080,720],'limits':'Whole photo appearance reserves excluded from fitting. Registered but unrefined provider pose; raw errors include pose. Translation-removed residual diagnostic not placement proof. Red mound center is approximate manual appearance feature, not exact rigid survey point. Other reserve views occluded by foreground foliage.'},indent=2))

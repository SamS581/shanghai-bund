"""Independent top-cap trace comparison, fixed training exclusion. Distances
to the actual projected cap mesh polyline; not full image or visibility score."""
import numpy as np,json
from pathlib import Path
p=Path('quality-pilot-387/rail-bay-497-actual');A=json.load(open(p/'crest-baseline.json'));B=json.load(open(p/'crest-candidate.json'))
tr={
'142.73-holdout':[[8,212],[25,211],[43,211],[56,211],[82,216],[100,220],[117,219],[125,219],[183,211],[203,209],[223,207],[242,205],[260,204],[282,202],[310,197],[330,196],[348,190]],
'163.88-holdout':[[121,278],[143,274],[164,271],[184,267],[202,264],[214,261],[260,249],[280,246],[302,241],[323,238],[343,233]],
'247.60-holdout':[[120,237],[141,231],[159,227],[174,215],[188,207],[206,201],[225,197],[243,194],[277,194],[299,197],[316,194]],
'49.75-holdout':[[4,238],[21,237],[41,237],[57,237],[77,232],[96,232],[117,232],[140,232],[167,226],[194,229],[218,224],[231,214],[250,206],[271,202],[290,199],[313,202],[343,205]],
'281.92-holdout':[[4,240],[22,234],[41,230],[60,226],[80,221],[100,217],[120,216],[147,209],[167,201],[192,200],[214,202],[234,203],[255,201],[282,197],[310,191],[331,190]],
}
# First three have unambiguous visible cap sections; additional two are
# exploratory because the perspective masks are less confidently annotated.
def residual(pts,uv):
 a=np.array(uv);a=a[np.argsort(a[:,0])];a=a[(a[:,0]>-25)&(a[:,0]<409)]
 if len(a)<2:return np.full(len(pts),np.nan)
 u=a[:-1];v=a[1:];e=v-u;d=np.array(pts)[:,None,:]-u;T=np.clip((d*e).sum(-1)/np.maximum((e*e).sum(-1),1e-8),0,1);return np.linalg.norm(d-T[...,None]*e,axis=-1).min(1)
rows=[]
for key,pts in tr.items():
 a=residual(pts,A[key]);b=residual(pts,B[key]);rows.append({'view':key,'n':len(pts),'baselineMedianPx':float(np.median(a)),'candidateMedianPx':float(np.median(b)),'baselineMeanPx':float(a.mean()),'candidateMeanPx':float(b.mean()),'exploratory':key in ('49.75-holdout','281.92-holdout')})
(p/'geometry-evaluation.json').write_text(json.dumps({'views':rows,'limits':'Approximate manually traced cap top centerlines in withheld whole photos. Nearest projected polyline distance; projected cap geometry, not color or exact occlusion.'},indent=2));print(rows)

"""Training-only periodic stripe fit; evaluate cross-station sign, no reserve data.
Equalize quarter-metre world samples rather than perspective-dense pixels."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import differential_evolution
J=Path('quality-pilot-387/journey-expansion-1493/signal-north-pavement-audit-1943')
a=np.load(J/'training-neutral-world-rays-private.npy')
rows={}
for r in [50,56,62]:
 b=a[a[:,0]==r]; key=np.floor(b[:,1:3]*4).astype(int);_,inv=np.unique(key,axis=0,return_inverse=True)
 count=np.bincount(inv); u=np.stack([np.bincount(inv,weights=b[:,k])/count for k in (1,2,3)],axis=1);u=u[count>=2]
 # robust per-source normalization and smooth slow illumination trend in q/ac
 x=np.column_stack([np.ones(len(u)),u[:,:2],u[:,1]**2]); y=u[:,2]; z=y-x@np.linalg.lstsq(x,y,rcond=None)[0]
 rows[r]=np.column_stack([u[:,:2],z])
def err(p,r):
 period,phase,slope,width=p
 q,d,l=rows[r].T
 b=np.abs((q-d*slope-phase+period/2)%period-period/2)
 mask=b<width/2; gap=(b>width/2+.22)&(b<period/2)
 if mask.sum()<8 or gap.sum()<8:return -.2
 return float(np.mean(l[gap])-np.mean(l[mask]))
def fit(rr):
 o=differential_evolution(lambda p:-np.mean([err(p,r) for r in rr]),[(4.3,5.4),(-2.7,2.7),(-.18,.10),(.4,1.1)],seed=137,maxiter=72,popsize=14,polish=False)
 return o.x
prev=[4.799507836239772,.08239592171032527,-.06403190291020441,.78]
res={'limits':'Only rows 50,56,62 and neutral selected projected ground rays. Equalized world resolution. Per-station smooth illumination removed. Higher positive contrast means locations match darker source bands. Not independent whole-photo validation.','previous':{'parameters':prev,'contrast':[err(prev,r) for r in rows]},'leaveOneTrainingStationOut':[]}
for hold in rows:
 fitr=[r for r in rows if r!=hold];p=fit(fitr)
 res['leaveOneTrainingStationOut'].append({'heldOut':hold,'p':p.tolist(),'trainContrast':[err(p,r) for r in fitr],'testContrast':err(p,hold)})
p=fit(list(rows));res['joint']={'parameters':p.tolist(),'contrast':[err(p,r) for r in rows]}
res['selectedForTrial']=bool(all(z['testContrast']>.005 for z in res['leaveOneTrainingStationOut']))
(J/'north-paving-contrast-fit-public.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))

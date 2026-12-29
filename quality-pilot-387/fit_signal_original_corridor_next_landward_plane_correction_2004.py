"""Refine widened next-region ground slope only where cross-supported
training-depth observations validate a bounded correction on distinct
training camera views. Preserve exact prior deck seam and reject weak fits."""
import numpy as np,json
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-next-landward-source-points-private.npz');H=json.load(open(R/'original-corridor-next-hedge-fit-private.json'));G=json.load(open(R/'original-corridor-next-refined-deck-private.json'));F=np.array(H['front']);land=np.array(G['landedge']);shore=np.array(G['shore']);ss=np.array(H['stations']);u=np.array(H['outwardLand']);p=D['world'];m=np.isin(D['label'],[0,1]);dist,i=cKDTree(land[:,:2]).query(p[:,:2]);s=np.sum((p[:,:2]-land[i,:2])*u[i],axis=1);w=np.sum((F[i,:2]-land[i,:2])*u[i],axis=1);h=p[:,2]-land[i,2];origH=F[i,2]-land[i,2];t=s/np.maximum(w,.01);err=h-origH*t;good=m&(s>.1)&(s<w-.1)&(abs(err)<.65);views=D['view'];out=[]
for lo in np.arange(ss[0],ss[-1],5):
 a=good&(ss[i]>=lo)&(ss[i]<lo+5);vid=np.unique(views[a]);ifit=a&~np.isin(views,vid[::4]);ival=a&np.isin(views,vid[::4])
 if ifit.sum()<80 or ival.sum()<20 or len(vid)<5:continue
 o=least_squares(lambda x:err[ifit]-x[0]*t[ifit],[0.],bounds=(-.32,.32),loss='soft_l1',f_scale=.10);delta=float(o.x[0]);e0=float(np.median(abs(err[ival])));e1=float(np.median(abs(err[ival]-delta*t[ival])));chosen=e1<.95*e0
 out.append(dict(station=float(lo+2.5),training=int(ifit.sum()),withheldTrainingDepth=int(ival.sum()),views=len(vid),deltaAtOuterEdgeM=delta,priorMedianM=e0,correctedMedianM=e1,selected=chosen))
 print(out[-1],flush=True)
(R/'original-corridor-next-landward-plane-corrections-private.json').write_text(json.dumps(out,indent=2));print('qualifying',sum(q['selected']for q in out),'of',len(out),flush=True)

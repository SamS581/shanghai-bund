"""Estimate local crowd density from anonymous visible feet in training frames.
No identity, tracking, appearance copying, or frame-specific person recreation.
Use only coarse aggregate independent snapshot density grounded in exact selected deck.
"""
from pathlib import Path
import numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');T=J/'signal-tree-instance-training-1826';O=J/'signal-local-crowd-audit-1836';O.mkdir(exist_ok=True);V=np.load(J/'signal-deck-native-ground-1808/selected-deck-grid-private.npz')['V'];cams={q['row']:q for q in json.load(open(T/'crown-training-cameras-public.json'))['views']}
# approximate feet of visible anonymous visitors in training views; only density aggregates published
marks={int(k):v for k,v in json.load(open(O/'anonymous-marks-private.json')).items()}
# Moller-Trumbore against exact graded deck grid triangulation.
cells=[]
for i in range(V.shape[0]-1):
 for j in range(V.shape[1]-1):
  cells.extend([(V[i,j],V[i+1,j],V[i+1,j+1]),(V[i,j],V[i+1,j+1],V[i,j+1])])
tri=np.asarray(cells);a=tri[:,0];e1=tri[:,1]-a;e2=tri[:,2]-a
def hit(C,D):
 h=np.cross(np.broadcast_to(D,e2.shape),e2);det=np.sum(e1*h,axis=1);ok=np.abs(det)>1e-9;inv=np.divide(1,det,out=np.zeros_like(det),where=ok);delta=C-a;u=np.sum(delta*h,axis=1)*inv;q=np.cross(delta,e1);v=q@D*inv;t=np.sum(e2*q,axis=1)*inv;ok&=(u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)&(t>.2)
 if not ok.any():return None
 return C+D*np.min(t[ok])
def visible_area(q):
 C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);center=tri.mean(1)-C;d=center@f;xx=(q['W']-1)/2+q['F']*(center@r)/d;yy=(q['H']-1)/2-q['F']*(center@u)/d;visible=(d>1)&(xx>0)&(xx<q['W'])&(yy>0)&(yy<q['H'])
 area=np.linalg.norm(np.cross(e1,e2),axis=1)/2;return float(area[visible].sum()),f,r,u
records=[];bins=np.arange(545,616,10);private={}
for row,pts in marks.items():
 q=cams[row];C=np.array(q['C']);area,f,r,u=visible_area(q);hits=[]
 for x,y in pts:
  D=f+(x-(q['W']-1)/2)*r/q['F']-(y-(q['H']-1)/2)*u/q['F'];D/=np.linalg.norm(D);p=hit(C,D)
  if p is not None:hits.append(p)
 hh=np.asarray(hits);hist=np.histogram(hh[:,2] if len(hh)else [],bins=bins)[0]
 records.append({'row':row,'approxVisibleDeckAreaM2':area,'markedFeet':len(pts),'onSelectedDeck':len(hits),'densityPer100M2VisibleLowerBound':len(hits)/area*100 if area else 0,'countsPerLongitudinalBin':hist.tolist()})
 private[str(row)]={'marks':pts,'worldHits':[p.tolist()for p in hits]}
(O/'anonymous-density-private.json').write_text(json.dumps(private))
(O/'anonymous-density-public.json').write_text(json.dumps({'limits':'Approximate manual anonymous visible-foot count, excludes partial/occluded people. Projected visible deck area neglects occlusion, lower bound on density. Overlapping views are separate snapshots, do not sum. Exact stored deck mesh prior, prior camera vertical uncertainty. Only coarse 10m bin counts public. No identities or clothing copied.', 'binEdgesZ':bins.tolist(),'records':records},indent=2));print(records)

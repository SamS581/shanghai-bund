"""OSM 446933531 parent contains mapped 30-storey tower 446933497;
previous generic mass erroneously treated entire parent as 106.9m. Test
joint podium/tower height configurations against training-only silhouettes.
No actual parent height tag; low podium hypotheses explicitly estimated.
Separate 28-storey nearby tower 446943992 also has height uncertainty."""
from pathlib import Path
import numpy as np,json
p0=Path('quality-pilot-387');src=(p0/'fit_white_panel_heights_1200.py').read_text();exec(compile(src.split('trials=[];selected={}')[0],'1200 shared training and raster','exec'))
ids=[90,86,183];A=raster(current,train)
def score_joint(B,views):
 rows=[]
 for q in views:
  k=q['name'];sky,build=maps[k];prev=A[k];now=B[k];M=np.isin(prev,ids)|np.isin(now,ids);sf0=int((sky&M&(prev>=0)).sum());sf1=int((sky&M&(now>=0)).sum());bt0=int((build&M&(prev>=0)).sum());bt1=int((build&M&(now>=0)).sum());rows.append({'case':k,'role':q['role'],'priorFalseSky':sf0,'newFalseSky':sf1,'priorBuildingOverlap':bt0,'newBuildingOverlap':bt1,'falseSkyRemoved':sf0-sf1,'buildingOverlapLost':bt0-bt1})
 return rows
trials=[]
for parent in [18.,28.,40.,55.,72.,90.,106.9]:
 for tower in [98.6,110.,120.]:
  for near in [91.8,105.,116.]:
   # Only plausible range from mapped floors 30 and 28; parent not a second tower.
   cand={}
   for i,h in zip(ids,[parent,tower,near]):
    v=np.asarray(D[i]['V']);v[v[:,1]>0,1]=h;cand[i]={'object':D[i]['object'],'V':v.tolist(),'F':D[i]['F'],'method':'OSM parent/child building part distinction; floor-constrained tower height and estimated podium'}
   B=raster({**current,**cand},train);rows=score_joint(B,train);f=aggregate(rows,fitkeys);c=aggregate(rows,checkkeys);obj=f['falseSkyRemoved']-3*max(0,f['buildingOverlapLost']);qual=(f['falseSkyRemoved']>100 and c['falseSkyRemoved']>50 and f['buildingOverlapLost']<=max(30,.015*f['priorBuildingOverlap']) and c['buildingOverlapLost']<=max(30,.02*c['priorBuildingOverlap']))
   trials.append({'heightsM':[parent,tower,near],'fit':f,'check':c,'objective':obj,'qualified':bool(qual),'geometry':cand})
good=[q for q in trials if q['qualified']];chosen=max(good,key=lambda x:x['objective'],default=None);sel=chosen['geometry'] if chosen else {};B=raster({**current,**sel},Q);old=raster(current,Q);metrics=[]
for q in Q:
 k=q['name'];sky,build=maps[k];a,b=old[k],B[k];M=np.isin(a,ids)|np.isin(b,ids);metrics.append({'case':k,'role':q['role'],'priorFalseSkyTarget':int((sky&M&(a>=0)).sum()),'candidateFalseSkyTarget':int((sky&M&(b>=0)).sum()),'priorTotalBuildingOverlap':int((build&(a>=0)).sum()),'candidateTotalBuildingOverlap':int((build&(b>=0)).sum())})
(d/'parent-tower-1205-private.json').write_text(json.dumps({str(k):v for k,v in sel.items()},indent=2));(d/'parent-tower-1205-public.json').write_text(json.dumps({'mappedSource':'OpenStreetMap ODbL 1.0: overlapping 446933531 and child 446933497 tagged 30 floors; 446943992 has 28 floors. Parent height untagged and hypotheses only.','trials':[{k:v for k,v in q.items() if k!='geometry'} for q in trials],'chosenHeights':chosen['heightsM'] if chosen else None,'independentGeometryComparison':metrics,'limits':'Train-only joint geometry test with two separate training checks, whole-photo holds evaluated after selection; no actual building height survey or rendered validation.'},indent=2));print('1205 chosen',chosen['heightsM'] if chosen else None,metrics,flush=True)

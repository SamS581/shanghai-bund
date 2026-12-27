"""Source-guided anonymous crowd layout for the existing west-shore forward view.

The count bands are conservative hand estimates of clearly visible pedestrians from
training source rows 73,75,79 and approximate projected 10m strips. No tracks,
identities, appearance or photographic human pixels are reconstructed.
Ground support is tested in the renderer before any actor can be instantiated.
"""
from pathlib import Path
import json,numpy as np
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-forward-anonymous-crowd-1915';O.mkdir(exist_ok=True)
a=np.array([249.126,578.819]);t=np.array([269.806,602.918])-a;t/=np.linalg.norm(t);n=np.array([t[1],-t[0]])
# Counts are conservative lower-range visual estimates, not precise totals.
observations=[
 {'row':73,'bandM':[-20,-10],'visibleEstimate':[8,13]},
 {'row':73,'bandM':[-10,0],'visibleEstimate':[9,14]},
 {'row':73,'bandM':[0,10],'visibleEstimate':[7,12]},
 {'row':75,'bandM':[-10,0],'visibleEstimate':[10,15]},
 {'row':75,'bandM':[0,10],'visibleEstimate':[7,11]},
 {'row':75,'bandM':[10,20],'visibleEstimate':[5,9]},
 {'row':75,'bandM':[20,30],'visibleEstimate':[7,12]},
 {'row':79,'bandM':[10,20],'visibleEstimate':[5,8]},
 {'row':79,'bandM':[20,30],'visibleEstimate':[7,11]},
 {'row':79,'bandM':[30,40],'visibleEstimate':[7,12]},
]
# Keep the central captured walking corridor clear. Density is intentionally lower
# than the photographed crowd; primarily river-side groups, scattered inland.
bands=[(-20,-10,8),(-10,0,9),(0,10,8),(10,20,7),(20,30,8),(30,35,4)]
rng=np.random.default_rng(1915);plans=[]
for lo,hi,count in bands:
 for k in range(count):
  options=[]
  for trial in range(180):
   q=float(rng.uniform(lo+.4,hi-.4));side='river' if rng.random()<.78 else 'inland'
   d=float(rng.uniform(2.0,4.8) if side=='river' else rng.uniform(10.6,13.2))
   p=a+t*q-n*d
   if any(np.linalg.norm(p-np.array(z['worldXZ']))<1.35 for z in plans):continue
   options.append((q,d,p,side))
  if not options:continue
  q,d,p,side=options[0]
  # River-edge standing visitors can look out; others face in either longitudinal direction.
  h=float(np.arctan2(t[0],t[1])+(np.pi if rng.random()<.48 else 0)+rng.uniform(-.27,.27))
  if side=='river' and rng.random()<.32:h=float(np.arctan2(n[0],n[1])+rng.uniform(-.35,.35))
  plans.append({'stationM':q,'inlandM':d,'worldXZ':p.tolist(),'side':side,'headingRad':h,'scale':float(rng.uniform(.91,1.07))})
rep={'limits':'Training-only coarse count ranges in approximate projected deck strips. Crowd is intentionally a synthetic lower-density static visual approximation, no person identity or trajectory; exact geometric standing support and clearance must be checked.','mastOriginXZ':a.tolist(),'alongXZ':t.tolist(),'riverwardXZ':n.tolist(),'trainingEstimates':observations,'targetBands':bands,'proposedCount':len(plans),'placements':plans,'minimumPlannedSpacingM':float(min(np.linalg.norm(np.array(p['worldXZ'])-np.array(q['worldXZ']))for i,p in enumerate(plans)for q in plans[:i]))}
(O/'crowd-layout-public.json').write_text(json.dumps(rep,indent=2));print('proposed',len(plans),'minimum separation',rep['minimumPlannedSpacingM'])

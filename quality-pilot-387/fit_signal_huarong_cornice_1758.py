"""Fit the visible long stone cornice to its independently mapped wall edge, training views only."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
O=Path('quality-pilot-387/journey-expansion-1493/signal-south-huarong-1757');d=json.load(open(O/'huarong-context-public.json'));cams={v['row']:v for v in d['views']};P=np.array(d['actual_polygon_xz'])
marks={63:[[510,325],[520,320],[530,316]],64:[[500,322],[510,317],[520,314]],67:[[515,312],[525,307],[535,302]],68:[[515,309],[525,305],[535,300]]}
def project(i,x):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=x-C;z=v@f;return np.column_stack([(q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z])
def err(h,i,obs):
 edge=project(i,np.array([[P[k,0],float(h),P[k,1]]for k in [4,5]]));a,b=edge;return np.array([y-(a[1]+(x-a[0])*(b[1]-a[1])/(b[0]-a[0]))for x,y in obs])
h=least_squares(lambda a:np.concatenate([err(a[0],i,o)for i,o in marks.items()]),[30],loss='soft_l1',f_scale=2).x[0]
out={'limits':'Conditional fit of the visible sloped stone cornice line at a horizontal world height on OSM edge 4 to 5. Marks are training-only; relationship to exact structure remains an assumption. No independent reserve fit used.','edgeIndices':[4,5],'fitY':float(h),'worldEdgeXZ':P[[4,5]].tolist(),'trainingMarks':marks,'trainingVerticalResidualPx':{i:err(h,i,o).tolist()for i,o in marks.items()},'trainingMedianAbsolutePx':float(np.median(np.abs(np.concatenate([err(h,i,o)for i,o in marks.items()]))))}
(O/'huarong-cornice-fit-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

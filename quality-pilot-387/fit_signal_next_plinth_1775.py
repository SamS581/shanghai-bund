"""Measure the next stone plinth from native reprojected imagery, keeping local whole views held out."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-south-parapet-next-1773';cams={q['row']:q for q in json.load(open(D/'parapet-camera-public.json'))['views']}
train=[81,83,84,86]; reserve=[82,85,87]
obs={'frontRightCap':{81:[120,590],83:[277,688],84:[455,664],86:[706,662],82:[121,610],85:[577,655],87:[930,631]},'frontRightBase':{81:[120,635],83:[275,769],84:[455,738],86:[706,737],82:[121,665],85:[577,725],87:[931,698]}}
def project(i,p):
 q=cams[i];c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=p-c;z=v@f;return np.array([(q['W']-1)/2+q['F']*v@r/z,(q['H']-1)/2-q['F']*v@u/z])
out={'limits':'Manually identified front-right cap and base corners of a second photographed plinth. Full-width coordinate grid reannotation fixes inconsistent crop-origin readings; independent reserve views do not guide the fit. No inferred wall between anchors selected.','training':train,'reserves':reserve,'features':{}}
for name,marks in obs.items():
 x=least_squares(lambda x:np.concatenate([project(i,x)-marks[i] for i in train]),[231,0,622],loss='soft_l1',f_scale=2).x
 out['features'][name]={'worldXYZ':x.tolist(),'marks':marks,'trainResidualPx':[float(np.linalg.norm(project(i,x)-marks[i])) for i in train],'reserveResidualPx':[float(np.linalg.norm(project(i,x)-marks[i])) for i in reserve]}
out['heightM']=float(out['features']['frontRightCap']['worldXYZ'][1]-out['features']['frontRightBase']['worldXYZ'][1])
(D/'next-plinth-fit-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

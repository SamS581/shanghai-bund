"""Triangulate the previously missing middle visual lamp plinth from separate training views."""
from pathlib import Path
from scipy.optimize import least_squares
import numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-middle-plinth-1801';A=J/'signal-south-parapet-views-1769';cam={q['row']:q for q in json.load(open(D/'middle-plinth-camera-public.json'))['views']};reserveCams={q['row']:q for q in json.load(open(A/'parapet-camera-public.json'))['views'] if q['row']in [78,79,80]}
# Corner correspondences and mast base in separately reprojected pre-existing training rows.
obs={'rightFrontCap':{75:[556,471],76:[555,477],77:[551,485],81:[487,528]},'rightFrontBase':{75:[555,499],76:[555,512],77:[551,528],81:[490,585]},'mastBase':{75:[551,464],76:[545,472],77:[539,480],81:[440,529],83:[487,493]}}
# Reserve marks from original independent photos; not used during fit. Row78 left corner cropped out.
reserve={'rightFrontCap':{78:[73,638],79:[351,655],80:[495,650]},'rightFrontBase':{78:[73,711],79:[351,727],80:[499,731]},'mastBase':{78:[40,639],79:[306,652],80:[449,649]}}
def project(q,p):
 c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=p-c;z=v@f;return np.array([(q['W']-1)/2+q['F']*v@r/z,(q['H']-1)/2-q['F']*v@u/z])
out={'limits':'Middle visual fixture triangulated only from separately reprojected predeclared training cameras. Three original independent photos retained as reserve; manual corner marks approximate. No fixture engineering.','features':{}}
for name,m in obs.items():
 p=least_squares(lambda p:np.concatenate([project(cam[i],p)-m[i]for i in m]),[235,-.6,589],loss='soft_l1',f_scale=2).x
 train=[float(np.linalg.norm(project(cam[i],p)-m[i]))for i in m];test=[float(np.linalg.norm(project(reserveCams[i],p)-reserve[name][i]))for i in reserve[name]]
 out['features'][name]={'worldXYZ':p.tolist(),'trainMarks':m,'reserveMarks':reserve[name],'trainingResidualPx':train,'reserveResidualPx':test};print(name,p,np.round(train,2),np.round(test,2))
out['heightM']=float(out['features']['rightFrontCap']['worldXYZ'][1]-out['features']['rightFrontBase']['worldXYZ'][1]);(D/'middle-plinth-fit-public.json').write_text(json.dumps(out,indent=2));print('height',out['heightM'])

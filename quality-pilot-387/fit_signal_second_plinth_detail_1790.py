"""Triangulate the width and visual mast location of the second stone plinth."""
import json,numpy as np
from scipy.optimize import least_squares
from pathlib import Path
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-south-parapet-next-1773';cams={q['row']:q for q in json.load(open(D/'parapet-camera-public.json'))['views']};right=json.load(open(D/'next-plinth-fit-public.json'))['features']['frontRightCap']['worldXYZ'];train=[81,83,84,86];reserve=[82,85,87]
obs={'leftFrontCap':{81:[65,584],83:[165,680],84:[305,663],86:[552,666],82:[43,609],85:[431,655],87:[815,637]},'mastBase':{81:[111,584],83:[237,673],84:[405,654],86:[645,653],82:[109,603],85:[526,650],87:[881,621]}}
def project(i,p):
 q=cams[i];c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=p-c;z=v@f;return np.array([(q['W']-1)/2+q['F']*v@r/z,(q['H']-1)/2-q['F']*v@u/z])
o={'limits':'Visual stone plinth width and rectangular mast foot estimated from four training views and checked on three local reserves. Mast height itself not independently measured; do not claim exact fixture dimensions.','features':{}}
for name,m in obs.items():
 P=least_squares(lambda x:np.concatenate([project(i,x)-m[i]for i in train]),right,loss='soft_l1',f_scale=2).x;o['features'][name]={'worldXYZ':P.tolist(),'trainResidualPx':[float(np.linalg.norm(project(i,P)-m[i]))for i in train],'reserveResidualPx':[float(np.linalg.norm(project(i,P)-m[i]))for i in reserve]};print(name,P,o['features'][name]['reserveResidualPx'])
o['widthM']=float(np.linalg.norm(np.array(o['features']['leftFrontCap']['worldXYZ'])-right));(D/'second-plinth-detail-public.json').write_text(json.dumps(o,indent=2));print(o['widthM'])

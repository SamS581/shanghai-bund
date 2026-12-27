"""Triangulate the visible Huarong roof apex and two distinct eave endpoints.
Marks are from source-native calibrated perspectives; reserves remain excluded."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
O=Path('quality-pilot-387/journey-expansion-1493/signal-south-huarong-1757');d=json.load(open(O/'huarong-context-public.json'));cams={v['row']:v for v in d['views']}
train=[63,64,67,68];reserve=[62,69,70]
# Native crop apex single physical feature; eave left break and right pyramid/low-curved-roof junction less certain.
marks={'apex':{62:[546,262],63:[546,258],64:[548,258],67:[545,250],68:[548,246],69:[546,246],70:[546,245]},
'left_eave':{62:[497,294],63:[493,291],64:[494,291],67:[493,290],68:[493,287],69:[491,286],70:[491,285]},
'right_pyramid_eave':{62:[562,281],63:[563,278],64:[565,278],67:[563,273],68:[566,269],69:[564,269],70:[565,266]}}
def cam(i):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);return C,f,r,u,q['F'],(q['W']-1)/2,(q['H']-1)/2
def ray(i,p):
 C,f,r,u,F,x,y=cam(i);v=f+(p[0]-x)/F*r-(p[1]-y)/F*u;return C,v/np.linalg.norm(v)
def project(i,P):
 C,f,r,u,F,x,y=cam(i);q=P-C;z=q@f;return np.array([x+F*(q@r)/z,y-F*(q@u)/z])
out={'limits':'Manually selected approximate image roof apex and eave junctions. Source cameras locally calibrated, training only; no survey-grade claim. Eave junctions uncertain and must be physically supported before use.','trainRows':train,'localReserveRows':reserve,'features':{}}
for name,obs in marks.items():
 A=np.zeros((3,3));b=np.zeros(3)
 for i in train:
  C,v=ray(i,obs[i]);m=np.eye(3)-np.outer(v,v);A+=m;b+=m@C
 p=np.linalg.solve(A,b);p=least_squares(lambda x:np.concatenate([project(i,x)-obs[i]for i in train]),p,loss='soft_l1',f_scale=1.5).x
 out['features'][name]={'worldXYZ':p.tolist(),'trainResidualPx':[float(np.linalg.norm(project(i,p)-obs[i]))for i in train],'reserveResidualPx':[float(np.linalg.norm(project(i,p)-obs[i]))for i in reserve],'marks':obs}
(O/'huarong-roof-fit-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

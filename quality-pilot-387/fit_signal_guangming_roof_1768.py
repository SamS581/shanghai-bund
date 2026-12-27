"""Triangulate Guangming Financial Building central spire from native calibrated camera views."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
O=Path('quality-pilot-387/journey-expansion-1493/signal-south-guangming-1768');d=json.load(open(O/'guangming-context-public.json'));cams={v['row']:v for v in d['views']};train=[59,63,67,73,77,81];reserve=[62,69,70]
marks={'spire_tip':{59:[521,153],63:[523,139],67:[527,129],73:[539,124],77:[547,121],81:[558,122],62:[523,145],69:[529,126],70:[533,123]},'spire_base':{59:[521,193],63:[523,179],67:[527,166],73:[539,157],77:[547,156],81:[558,154],62:[523,185],69:[529,163],70:[533,159]}}
def cam(i):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);return C,f,r,u,q['F'],(q['W']-1)/2,(q['H']-1)/2
def ray(i,p):
 C,f,r,u,F,x,y=cam(i);v=f+(p[0]-x)/F*r-(p[1]-y)/F*u;return C,v/np.linalg.norm(v)
def project(i,P):
 C,f,r,u,F,x,y=cam(i);q=P-C;z=q@f;return np.array([x+F*(q@r)/z,y-F*(q@u)/z])
out={'limits':'Six native training views; held-out local three views are evaluated after fit. Point marks approximate; no surveyed building height. Actual crown has stepped metallic glass sides and antenna. Structural shaft/podium still to fit.','trainRows':train,'localReserveRows':reserve,'features':{}}
for name,obs in marks.items():
 A=np.zeros((3,3));b=np.zeros(3)
 for i in train:
  C,v=ray(i,obs[i]);m=np.eye(3)-np.outer(v,v);A+=m;b+=m@C
 p=np.linalg.solve(A,b);p=least_squares(lambda x:np.concatenate([project(i,x)-obs[i]for i in train]),p,loss='soft_l1',f_scale=1.5).x
 out['features'][name]={'worldXYZ':p.tolist(),'trainResidualPx':[float(np.linalg.norm(project(i,p)-obs[i]))for i in train],'reserveResidualPx':[float(np.linalg.norm(project(i,p)-obs[i]))for i in reserve],'marks':obs}
 print(name,np.round(p,3),np.round(out['features'][name]['reserveResidualPx'],2))
(O/'guangming-roof-fit-public.json').write_text(json.dumps(out,indent=2))

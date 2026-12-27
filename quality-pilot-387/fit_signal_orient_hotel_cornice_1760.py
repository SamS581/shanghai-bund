"""Native view landmarks of architect-identified Oriental Hotel. Local reserves excluded."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
O=Path('quality-pilot-387/journey-expansion-1493/signal-south-orient-hotel-1759');d=json.load(open(O/'orient-context-public.json'));cams={v['row']:v for v in d['views']};train=[63,64,67,68];reserve=[62,69,70]
marks={
'roof_south_tip':{62:[455,301],63:[452,296],64:[450,296],67:[441,287],68:[441,285],69:[437,282],70:[436,275]},
'roof_corner_bend':{62:[482,282],63:[480,275],64:[479,272],67:[477,256],68:[476,254],69:[476,250],70:[475,244]},
'roof_front_corner':{62:[521,277],63:[521,270],64:[521,267],67:[521,252],68:[521,248],69:[521,244],70:[521,239]},
'roof_north_tip':{62:[664,290],63:[668,285],64:[670,281],67:[679,271],68:[682,267],69:[684,267],70:[688,267]},
'main_cornice_bend':{62:[482,321],63:[480,316],64:[478,314],67:[475,306],68:[474,304],69:[475,301],70:[474,298]},
'main_cornice_front_corner':{62:[521,320],63:[521,315],64:[521,313],67:[521,305],68:[521,303],69:[521,301],70:[521,298]},
'main_cornice_north_tip':{62:[682,330],63:[686,324],64:[689,320],67:[702,315],68:[705,312],69:[708,313],70:[713,314]},
'main_cornice_south_tip':{62:[446,344],63:[442,340],64:[439,339],67:[429,332],68:[428,330],69:[425,326],70:[423,323]}}
def cam(i):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);return C,f,r,u,q['F'],(q['W']-1)/2,(q['H']-1)/2
def ray(i,p):
 C,f,r,u,F,x,y=cam(i);v=f+(p[0]-x)/F*r-(p[1]-y)/F*u;return C,v/np.linalg.norm(v)
def project(i,P):
 C,f,r,u,F,x,y=cam(i);q=P-C;z=q@f;return np.array([x+F*(q@r)/z,y-F*(q@u)/z])
out={'limits':'Native calibrated triangulation of manually marked roof and cornice corners. Four training panoramas, three separate local reserves. Feature names are screen-relative until geometry fit confirms orientation; architect height is reference not imposed.','trainRows':train,'localReserveRows':reserve,'features':{}}
for name,obs in marks.items():
 A=np.zeros((3,3));b=np.zeros(3)
 for i in train:
  C,v=ray(i,obs[i]);m=np.eye(3)-np.outer(v,v);A+=m;b+=m@C
 p=np.linalg.solve(A,b);p=least_squares(lambda x:np.concatenate([project(i,x)-obs[i]for i in train]),p,loss='soft_l1',f_scale=1.5).x
 out['features'][name]={'worldXYZ':p.tolist(),'trainResidualPx':[float(np.linalg.norm(project(i,p)-obs[i]))for i in train],'reserveResidualPx':[float(np.linalg.norm(project(i,p)-obs[i]))for i in reserve],'marks':obs}
(O/'orient-fit-refined-public.json').write_text(json.dumps(out,indent=2))
for k,v in out['features'].items():print(k,np.round(v['worldXYZ'],2),np.round(v['reserveResidualPx'],2))
# Shared roof and cornice plane refine, architect height 76.5m minus local grade ~3.4m is a weak prior.
# The actual measured upper corners are not all guaranteed to be on the same level, so compare residuals.
for group,keys,prior in [('roof',[k for k in marks if k.startswith('roof')],73.1),('cornice',[k for k in marks if k.startswith('main')],64.8)]:
 init=[prior]+[q for k in keys for q in np.array(out['features'][k]['worldXYZ'])[[0,2]]]
 def unpack(x,j):return np.array([x[1+2*j],x[0],x[2+2*j]])
 def resid(x):
  rr=[project(i,unpack(x,j))-marks[k][i]for j,k in enumerate(keys)for i in train]
  return np.r_[np.concatenate(rr),.8*(x[0]-prior)] 
 sol=least_squares(resid,init,loss='soft_l1',f_scale=1.5).x
 out[group+'SharedPlane']={'heightY':float(sol[0]),'priorY':prior,'features':{}}
 for j,k in enumerate(keys):
  pt=unpack(sol,j);v={'worldXYZ':pt.tolist(),'trainResidualPx':[float(np.linalg.norm(project(i,pt)-marks[k][i]))for i in train],'reserveResidualPx':[float(np.linalg.norm(project(i,pt)-marks[k][i]))for i in reserve]};out[group+'SharedPlane']['features'][k]=v;print(group,k,np.round(pt,2),np.round(v['reserveResidualPx'],2))
(O/'orient-fit-refined-public.json').write_text(json.dumps(out,indent=2))

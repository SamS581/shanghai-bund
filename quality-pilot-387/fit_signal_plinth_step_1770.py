"""Triangulate actual distinct concrete lamp-plinth corners across adjacent native views.
Do not infer a full straight wall from disparate edges; local 3D anchors only.
"""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
O=Path('quality-pilot-387/journey-expansion-1493/signal-south-stone-parapet-1767');C=O.parent/'signal-south-parapet-views-1769';d=json.load(open(C/'parapet-camera-public.json'));cams={v['row']:v for v in d['views']}
marks={'right_wall_step_cap':{'train':{71:[404,573],73:[526,614],74:[647,636]},'reserve':{72:[435,595]}},'right_front_cap':{'train':{71:[389,572],73:[509,614],74:[630,640]},'reserve':{72:[416,597]}},'right_front_base':{'train':{71:[389,614],73:[509,669],74:[631,699]},'reserve':{72:[417,646]}},'left_front_cap':{'train':{71:[329,566],73:[410,603],74:[518,630],75:[851,665]},'reserve':{72:[343,588],76:[1030,677]}}}
def cam(i):
 q=cams[i];c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);return c,f,r,u,q['F'],(q['W']-1)/2,(q['H']-1)/2
def project(i,P):
 c,f,r,u,F,x,y=cam(i);q=P-c;z=q@f;return np.array([x+F*(q@r)/z,y-F*(q@u)/z])
def ray(i,p):
 c,f,r,u,F,x,y=cam(i);v=f+(p[0]-x)/F*r-(p[1]-y)/F*u;return c,v/np.linalg.norm(v)
out={'limits':'Approximate manual matches of cap and base of same lamppost plinth in adjacent photos. Separate rows72/76 withheld for local feature evaluation. Actual stone wall extent/other plinths and walkable floor need further verification.','features':{}}
for k,m in marks.items():
 A=np.zeros((3,3));b=np.zeros(3)
 for i,v in m['train'].items():
  c,r=ray(i,v);Q=np.eye(3)-np.outer(r,r);A+=Q;b+=Q@c
 p=np.linalg.solve(A,b);p=least_squares(lambda x:np.concatenate([project(i,x)-v for i,v in m['train'].items()]),p,loss='soft_l1',f_scale=2).x
 out['features'][k]={'worldXYZ':p.tolist(),'marks':m,'trainResidualPx':{i:float(np.linalg.norm(project(i,p)-v))for i,v in m['train'].items()},'reserveResidualPx':{i:float(np.linalg.norm(project(i,p)-v))for i,v in m['reserve'].items()}}
 print(k,np.round(p,3),out['features'][k]['reserveResidualPx'])
P={k:np.array(m['worldXYZ'])for k,m in out['features'].items()};out['widthM']=float(np.linalg.norm(P['right_front_cap']-P['left_front_cap']));out['rightHeightM']=float(P['right_front_cap'][1]-P['right_front_base'][1]);out['verticalBaseOffsetM']=float(np.linalg.norm((P['right_front_cap']-P['right_front_base'])[[0,2]]));(O/'plinth-step-public.json').write_text(json.dumps(out,indent=2));print('width height lateral',out['widthM'],out['rightHeightM'],out['verticalBaseOffsetM'])

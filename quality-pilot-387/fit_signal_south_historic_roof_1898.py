"""Source-only triangulation of the south-facing historic roof apex and dome."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-south-historic-roof-1898';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(J/'signal-forward-source-1868/forward-cameras-public.json'))['views']}
marks={'pyramidApex':{60:[834,244],63:[817,230],65:[815,223],67:[829,214],71:[876,201],73:[889,189],75:[920,170],77:[938,155],79:[984,128],81:[1006,109]},'domeCrown':{71:[940,206],75:[1006,165],77:[1036,143]},'pyramidLeftEave':{71:[810,248],75:[842,226],77:[857,211],79:[891,194],81:[906,181]},'pyramidNearEave':{71:[896,226],75:[937,198],77:[964,181],79:[1005,157],81:[1034,138]}}
def frame(i):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);return C,f,r,u,q
def ray(i,xy):
 C,f,r,u,q=frame(i);d=f+(xy[0]-(q['W']-1)/2)*r/q['F']-(xy[1]-(q['H']-1)/2)*u/q['F'];return C,d/np.linalg.norm(d)
def proj(i,X):
 C,f,r,u,q=frame(i);d=X-C;z=d@f;return np.array([(q['W']-1)/2+q['F']*(d@r)/z,(q['H']-1)/2-q['F']*(d@u)/z])
results={}
for name,obs in marks.items():
 assert all(cams[i]['role']=='training' for i in obs)
 A=[];B=[]
 for i,xy in obs.items():
  C,d=ray(i,xy);M=np.eye(3)-np.outer(d,d);A.append(M);B.append(M@C)
 x=np.linalg.lstsq(np.concatenate(A),np.concatenate(B),rcond=None)[0]
 def residual(X):return np.concatenate([proj(i,X)-xy for i,xy in obs.items()])
 f=least_squares(residual,x,loss='soft_l1',f_scale=2.)
 errs=np.linalg.norm(residual(f.x).reshape(-1,2),axis=1)
 results[name]={'XYZ':f.x.tolist(),'trainingRows':list(obs),'pixelErrors':errs.tolist(),'medianTrainingPx':float(np.median(errs)),'status':'candidate only; reserve verification required'}
 print(name,results[name])
(O/'historic-roof-fit-public.json').write_text(json.dumps({'limits':'Manual points from training-only calibrated imagery; roof shape not yet validated. Rounded dome crown is a view-dependent silhouette, hence approximate.','marks':marks,'fits':results},indent=2))

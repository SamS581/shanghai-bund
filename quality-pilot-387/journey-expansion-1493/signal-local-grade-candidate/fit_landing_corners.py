from crop_context import *
import crop_context as cc
from scipy.optimize import least_squares
cc.F=720;target=[191.5,-4.1,518.]
tracks={
# extreme dark-band end is visible through four or five poses; which physical corner is projected most extreme can change.
'band_north_end_near_candidate':{57:[866,255],58:[720,253],59:[607,268],60:[528,286],61:[469,298]},
# adjacent planter-row end clearly exposed (rectangular outer dark planting strip)
'planted_strip_end_candidate':{57:[920,233],58:[735,185],59:[498,237],60:[365,262],61:[330,284]},
}
def fit(obs):
 A=[];B=[]
 for i,(x,y)in obs.items():
  f,r,u=basis(C[i],target);ray=unit(f+(x-W/2+.5)*r/720-(y-H/2+.5)*u/720);P=np.eye(3)-np.outer(ray,ray);A.append(P);B.append(P@C[i])
 p=np.linalg.lstsq(np.concatenate(A),np.concatenate(B),rcond=None)[0]
 fun=lambda p:np.concatenate([project(C[i],p,target)-xy for i,xy in obs.items()])
 p=least_squares(fun,p,loss='soft_l1',f_scale=2.).x;e={i:float(np.linalg.norm(project(C[i],p,target)-xy))for i,xy in obs.items()};return p,e
rows={}
for k,obs in tracks.items():
 p,e=fit(obs);print(k,p,e);rows[k]={'xyz':p.tolist(),'errorsPx':e,'medianPx':float(np.median(list(e.values())))}
(O/'landing-corner-trials-private.json').write_text(json.dumps(rows,indent=2))

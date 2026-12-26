import crop_context as cc
from crop_context import *
from make_planter import target
from scipy.optimize import least_squares
cc.F=850
tracks={
'outer_elbow_top':{64:[610,400],65:[621.5,394],66:[619,386],68:[608,374],69:[599,374],70:[590,374],71:[588,369]},
'outer_short_tip_top':{64:[670,399],65:[680,390],66:[670,379],68:[638,361],69:[624,365],70:[608,361],71:[602,362]},
'outer_far_end_top':{64:[603,335],65:[586,335],66:[561,332],68:[525,345],69:[522,350],70:[520,356],71:[521,357]},
'inner_elbow_top':{64:[629,388],65:[633,378],66:[623,371]},
'inner_short_tip_top':{64:[661,389],65:[667,381],66:[660,369]},
}
def fit(obs):
 A=[];B=[]
 for i,(x,y)in obs.items():
  f,r,u=basis(C[i],target);ray=unit(f+(x-W/2+.5)*r/850-(y-H/2+.5)*u/850);P=np.eye(3)-np.outer(ray,ray);A.append(P);B.append(P@C[i])
 p=np.linalg.lstsq(np.concatenate(A),np.concatenate(B),rcond=None)[0]
 fun=lambda p:np.concatenate([project(C[i],p,target)-xy for i,xy in obs.items()])
 p=least_squares(fun,p,loss='soft_l1',f_scale=1.8).x
 e={i:float(np.linalg.norm(project(C[i],p,target)-xy))for i,xy in obs.items()}
 return p,e
fits={}
for k,obs in tracks.items():
 p,e=fit(obs);lo={i:float(np.linalg.norm(project(C[i],fit({j:xy for j,xy in obs.items()if i!=j})[0],target)-obs[i]))for i in obs}
 fits[k]={'xyz':p.tolist(),'errorsPx':e,'looPx':lo,'medianPx':float(np.median(list(e.values()))),'medianLOOPx':float(np.median(list(lo.values())))}
 print(k,p,e,lo)
(O/'bench-manual-private.json').write_text(json.dumps({'tracks':tracks,'fits':fits},indent=2))

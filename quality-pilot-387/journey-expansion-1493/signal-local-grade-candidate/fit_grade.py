import crop_context as cc
from crop_context import *
from make_planter import target
from scipy.optimize import least_squares
cc.F=850
tracks={
'band_end_far':{64:[205,482],65:[241,506],66:[291,519],68:[462,501],69:[492,480],70:[507,452]},
'band_end_near':{64:[100,623],65:[190,667],66:[312,670],68:[591,575],69:[611,533]},
'cover_far_left':{64:[344,583],65:[434,598],66:[520,581],68:[662,500],69:[663,476]},
'cover_far_right':{64:[385,580],65:[479,590],66:[556,570],68:[679,490],69:[677,470]},
'cover_near_left':{64:[338,608],65:[435,622],66:[537,603],68:[685,512],69:[685,484]},
'cover_near_right':{64:[378,608],65:[480,615],66:[574,592],68:[700,501],69:[698,476]},
'plant_cover_far_left':{64:[691,369],65:[680,359],66:[647,351],68:[590,354],69:[580,354]},
'plant_cover_far_right':{64:[717,369],65:[699,359],66:[670,348],68:[608,349],69:[594,351]},
'plant_cover_near_right':{64:[729,397],65:[718,383],66:[698,369],68:[639,361],69:[622,360]},
'plant_cover_near_left':{64:[703,397],65:[697,385],66:[680,375]},
}
def fit(obs):
 A=[];B=[]
 for i,(x,y)in obs.items():
  f,r,u=basis(C[i],target);ray=unit(f+(x-W/2+.5)*r/850-(y-H/2+.5)*u/850);P=np.eye(3)-np.outer(ray,ray);A.append(P);B.append(P@C[i])
 p=np.linalg.lstsq(np.concatenate(A),np.concatenate(B),rcond=None)[0]
 fun=lambda p:np.concatenate([project(C[i],p,target)-xy for i,xy in obs.items()])
 p=least_squares(fun,p,loss='soft_l1',f_scale=2.).x;e={i:float(np.linalg.norm(project(C[i],p,target)-xy))for i,xy in obs.items()};return p,e
rows={}
for k,obs in tracks.items():
 p,e=fit(obs);l={i:float(np.linalg.norm(project(C[i],fit({j:q for j,q in obs.items()if i!=j})[0],target)-xy))for i,xy in obs.items()};rows[k]={'xyz':p.tolist(),'residualsPx':e,'looPx':l,'medianPx':float(np.median(list(e.values()))),'medianLOOPx':float(np.median(list(l.values())))};print(k,p,np.round(list(e.values()),1),np.round(list(l.values()),1))
(O/'grade-tracks-private.json').write_text(json.dumps({'tracks':tracks,'fits':rows},indent=2))

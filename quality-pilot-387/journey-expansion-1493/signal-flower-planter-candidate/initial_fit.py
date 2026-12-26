from crop_context import *
import crop_context as cc
from scipy.optimize import least_squares
cc.F=720;target=[191.5,-4.1,518.]
def fit(obs,tgt=target,focal=720):
 cc.F=focal;As=[];bs=[]
 for i,xy in obs.items():
  f,r,u=basis(C[i],tgt);v=unit(f+(xy[0]-W/2+.5)/focal*r-(xy[1]-H/2+.5)/focal*u);P=np.eye(3)-np.outer(v,v);As.append(P);bs.append(P@C[i])
 p=np.linalg.lstsq(np.concatenate(As),np.concatenate(bs),rcond=None)[0]
 fun=lambda p:np.concatenate([project(C[i],p,tgt)-xy for i,xy in obs.items()])
 p=least_squares(fun,p,loss='soft_l1',f_scale=2).x;return p,{i:float(np.linalg.norm(project(C[i],p,tgt)-xy))for i,xy in obs.items()}
obs={59:[596,216],60:[484,242],61:[422,253],62:[350,281],63:[309,321]}
p,e=fit(obs);print(p,e,{i:project(C[i],p,target).tolist()for i in range(57,65)})

import json,numpy as np
from crop_context import *
from scipy.optimize import least_squares
train=[40,48,52,56,60,64]
hold=[72,80,88]
target=targets['kaishi'][0]
# Manually digitized feature centres in the same perspective-crop coordinates.
# Roof finial body starts above dome shell; dome shell summit and eaves base are distinct.
tracks={
'dome_cap_apex':{40:[529,310],48:[555,302],52:[573,301],56:[586,305],60:[599,307],64:[621,309]},
'dome_eave_center':{40:[527,334],48:[555,328],52:[573,328],56:[586,333],60:[599,337],64:[620,337]},
'drum_base_center':{40:[527,371],48:[554,368],52:[573,369],56:[587,370],60:[600,372],64:[620,390]},
'wing_left_corner_cornice':{48:[434,351],52:[463,352],56:[488,351],60:[517,347]},
'dome_left_eave':{40:[500,332],48:[524,329],52:[544,328],56:[554,333],60:[568,337],64:[593,337]},
'dome_right_eave':{40:[552,332],48:[584,330],52:[604,328],56:[619,333],60:[633,339],64:[647,340]},
}
def solve(d):
 A=[];B=[]
 for i,(x,y) in d.items():
  f,r,u=basis(C[i],target);ray=unit(f+(x-W/2+.5)*r/F-(y-H/2+.5)*u/F);P=np.eye(3)-np.outer(ray,ray);A.append(P);B.append(P@C[i])
 x=np.linalg.lstsq(np.concatenate(A),np.concatenate(B),rcond=None)[0]
 func=lambda p:np.concatenate([project(C[i],p,target)-xy for i,xy in d.items()])
 p=least_squares(func,x,loss='soft_l1',f_scale=2.5).x
 return p,{str(i):float(np.linalg.norm(project(C[i],p,target)-xy))for i,xy in d.items()}
fit={}
for k,d in tracks.items():
 p,e=solve(d);fit[k]={'xyz':p.tolist(),'fitErrorPixels':e,'median':float(np.median(list(e.values())))}
 print(k,p,np.round(list(e.values()),1))
print('poly',poly['439877626'])
for i in [72,80,88]:
 print(i,{k:project(C[i],np.array(v['xyz']),target).round(1).tolist() for k,v in fit.items()})
(O/'landmarks-private.json').write_text(json.dumps({'tracks':tracks,'fits':fit},indent=2))

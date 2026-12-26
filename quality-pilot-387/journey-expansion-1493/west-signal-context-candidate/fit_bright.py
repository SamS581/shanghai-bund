from crop_context import *
import crop_context as cc
cc.F=500
from scipy.optimize import least_squares
target=[162,49,622]
# Remapped perspective uses F500, same output dimensions.
tracks={
'antenna_tip':{28:[523,133],36:[519,115],44:[515,94],52:[510,70],56:[508,59]},
'crown_peak':{28:[523,162],36:[519,148],44:[515,130],52:[510,105],56:[508,98]},
'crown_right_shoulder':{28:[544,210],36:[542,196],44:[541,176],52:[542,155],56:[541,143]},
'crown_left_shoulder':{28:[502,205],36:[497,194],44:[493,175],52:[482,148],56:[476,135]},
'main_east_corner_at_top':{28:[493.3,238.7],36:[494.3,224.3],44:[483,206],52:[480.3,178.3],56:[480.3,164.7]},
'main_right_corner_at_top':{28:[543.3,242.3],36:[544.7,230.7],44:[546.7,216.7],52:[550.3,198.3],56:[550.7,187.7]},
'main_left_stepped_corner':{28:[478,253.3],36:[470.3,239.3],44:[461.7,221],52:[453.3,194.3],56:[451.7,178]},
'neighbor_roof_corner':{28:[557,355],36:[553,355],44:[557,350],52:[596,339],56:[616,334]}, # ambiguous at 28/36; report only
}
def solve(d):
 A=[];B=[]
 for i,(x,y) in d.items():
  f,r,u=basis(C[i],target);ray=unit(f+(x-W/2+.5)*r/500-(y-H/2+.5)*u/500);P=np.eye(3)-np.outer(ray,ray);A.append(P);B.append(P@C[i])
 x=np.linalg.lstsq(np.concatenate(A),np.concatenate(B),rcond=None)[0]
 func=lambda p:np.concatenate([project(C[i],p,target)-xy for i,xy in d.items()])
 p=least_squares(func,x,loss='soft_l1',f_scale=2.).x
 return p,{str(i):float(np.linalg.norm(project(C[i],p,target)-xy))for i,xy in d.items()}
fit={}
for k,d in tracks.items():
 p,e=solve(d);fit[k]={'xyz':p.tolist(),'fitErrorPixels':e,'median':float(np.median(list(e.values())))}
 print(k,p,np.round(list(e.values()),1))
print('map',poly['1156865543'])
(O/'bright-landmarks-private.json').write_text(json.dumps({'tracks':tracks,'fits':fit},indent=2))

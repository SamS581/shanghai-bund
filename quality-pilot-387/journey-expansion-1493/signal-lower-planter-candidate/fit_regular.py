from fit_bench import *
# Physical L bench constrained common top plane and right angle. 
# Fit outer elbow, long and short ends; two width parameters can differ.
def model(p):
 x,y,z,t,l,s,wl,ws=p;u=np.array([np.cos(t),0,np.sin(t)]);v=np.array([-np.sin(t),0,np.cos(t)])
 a=np.array([x,y,z]);return {'outer_elbow_top':a,'outer_far_end_top':a+l*u,'outer_short_tip_top':a+s*v,'inner_elbow_top':a+ws*u+wl*v,'inner_short_tip_top':a+s*v+ws*u,'inner_far_end_inferred':a+l*u+wl*v}
def fun(p):
 d=model(p)
 return np.concatenate([project(C[i],d[k],target)-xy for k,obs in tracks.items()for i,xy in obs.items()])
p0=[191.2,-5.88,544.93,np.arctan2(1.94,-2.9),3.49,1.19,.45,.45]
lo=[190.5,-6.2,544.2,1.9,2.7,.7,.23,.23];hi=[191.8,-5.5,545.5,2.9,4.4,1.8,.85,.85]
p=least_squares(fun,p0,bounds=(lo,hi),loss='soft_l1',f_scale=2.).x
mm=model(p);print('pars',p, 'med',np.median(np.linalg.norm(fun(p).reshape(-1,2),axis=1)))
for k,obs in tracks.items():print(k,mm[k],{i:round(float(np.linalg.norm(project(C[i],mm[k],target)-xy)),2) for i,xy in obs.items()})
r={'parameters':p.tolist(),'points':{k:x.tolist()for k,x in mm.items()},'medianPx':float(np.median(np.linalg.norm(fun(p).reshape(-1,2),axis=1))),'residualsPerTrack':{k:{i:float(np.linalg.norm(project(C[i],mm[k],target)-xy))for i,xy in obs.items()}for k,obs in tracks.items()}}
(O/'bench-regular-fit-private.json').write_text(json.dumps(r,indent=2))

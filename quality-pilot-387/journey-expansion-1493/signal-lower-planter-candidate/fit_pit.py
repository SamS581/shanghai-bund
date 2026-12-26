from fit_bench import *
# Soil pit ellipse outer edge; tangent points vary across view, so fit bounds not correspondence. 
# Some pit edge foliage/strut shadows blur; use conservative bounds.
obs={64:[486,373,523,390],65:[482,376,520,393],66:[481,378,517,392],68:[488,383,518,398],69:[497,384,523,397]}
theta=np.linspace(0,2*np.pi,96,endpoint=False)
def bounds(p,i):
 x,y,z,r=p;q=np.c_[x+r*np.cos(theta),np.full(len(theta),y),z+r*np.sin(theta)];q=np.array([project(C[i],v,target)for v in q]);return np.r_[q.min(0),q.max(0)]
def fun(p,d=obs):return np.concatenate([bounds(p,i)-q for i,q in d.items()])
p=least_squares(fun,[190.92,-6.3,547.83,.38],bounds=([190.4,-6.9,547.2,.18],[191.5,-5.9,548.5,.65]),loss='soft_l1',f_scale=2.).x
print(p, 'errs',np.round(fun(p).reshape(-1,4),1))
loo={}
for i,q in obs.items():
 a=least_squares(lambda p:fun(p,{j:v for j,v in obs.items()if j!=i}),p,bounds=([190.4,-6.9,547.2,.18],[191.5,-5.9,548.5,.65]),loss='soft_l1',f_scale=2.).x;loo[i]=float(np.mean(abs(bounds(a,i)-q)))
r={'paramsXYZRadius':p.tolist(),'observedBBoxXYXY':obs,'medianAbsoluteEdgePx':float(np.median(abs(fun(p)))),'looMeanAbsoluteEdgePx':loo,'limits':'Manual source silhouette tangent bounds of soil pit; radius assumes horizontal circle. Ambiguous shadows may bias estimates.'}
(O/'tree-pit-fit-private.json').write_text(json.dumps(r,indent=2))
print(r)

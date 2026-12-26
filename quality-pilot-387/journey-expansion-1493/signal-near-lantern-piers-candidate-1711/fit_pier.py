from predictor import *
from scipy.optimize import least_squares
# IDs 0,1 left rear/front, 2,3 right rear/front; 4-7 lower counterparts.
obs={
'B':{'train':[(54,'lower-east',1,[322,511]),(54,'lower-east',3,[485,498]),(54,'lower-east',5,[329,611]),(54,'lower-east',7,[485,600]),
(53,'south',1,[11,665]),(53,'south',7,[110,699]),
(55,'lower-east',2,[181,495]),(55,'lower-east',3,[170,520]),(55,'lower-east',7,[179,628])],
'reserve':[(56,'north',2,[395,625]),(56,'north',3,[370,637]),(56,'north',7,[370,734])]},
'A':{'train':[(51,'lower-east',1,[300,535]),(51,'lower-east',5,[308,641]),(51,'lower-east',7,[466,627]),(53,'north',2,[378,605]),(53,'north',7,[348,706])],
'reserve':[(52,'north',2,[586,666])]}
}
keys=['north_rear','north_front','south_rear','south_front','north_rear_bottom','north_front_bottom','south_rear_bottom','south_front_bottom']
def points(k):
 x,z,y,h,w,d,theta=k
 aa=np.array([np.sin(theta),0,np.cos(theta)]);nn=np.array([-aa[2],0,aa[0]])
 q=np.array([x,y,z]);p=np.array([q+sgn*w*aa+sn*d*nn for sgn in [-1,1]for sn in [-1,1]])
 return np.r_[p,p+[0,-h,0]]
def fit(which, locked=None):
 c=cent[which];k0=[c[0],c[2],c[1]-.025,1.05,.76,.28,np.arctan2(a[0],a[2])]
 if locked is not None:k0[-1]=locked
 def fun(k):
  p=points(k);return np.array([proj(i,kd,p[j])-xy for i,kd,j,xy in obs[which]['train']]).ravel()
 bounds=([c[0]-.45,c[2]-.45,c[1]-.30,.6,.4,.15,.20],[c[0]+.45,c[2]+.45,c[1]+.20,1.5,1.1,.60,.85])
 if locked is not None: bounds[0][-1]=locked-1e-7;bounds[1][-1]=locked+1e-7
 r=least_squares(fun,k0,bounds=bounds,loss='soft_l1',f_scale=2)
 p=points(r.x)
 def errors(split):
  return [{'camera':i,'view':kd,'feature':keys[j],'observed':xy,'projected':proj(i,kd,p[j]).tolist(),'errorPx':float(np.linalg.norm(proj(i,kd,p[j])-xy))}for i,kd,j,xy in obs[which][split]]
 rr={s:errors(s) for s in ['train','reserve']}
 print(which,r.x,'range',np.max(np.abs(r.active_mask)), 'fit',[(s,np.round([z['errorPx']for z in v],2))for s,v in rr.items()])
 print([(s,[(z['feature'],np.round(z['projected'],1).tolist())for z in v])for s,v in rr.items()])
 print('vertical',r.x[2],r.x[2]-r.x[3],'foot',c[1])
 return {'parameters':r.x.tolist(),'cornersXYZ':dict(zip(keys,p.tolist())),'errors':rr,'activeBounds':r.active_mask.tolist(),'topY':r.x[2],'bottomY':r.x[2]-r.x[3]}
if __name__=='__main__':
 b=fit('B');aa=fit('A');(P/'fit-piers-public.json').write_text(json.dumps({'B':b,'A':aa},indent=2))

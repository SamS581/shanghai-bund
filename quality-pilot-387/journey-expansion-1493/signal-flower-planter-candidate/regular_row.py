import crop_context as cc
from crop_context import *
from scipy.optimize import least_squares
from initial_fit import fit
target=[176.,-5.1,518.2];cc.F=1100;d=json.load(open(O/'planter-tracks-private.json'));tracks={k:{int(i):v for i,v in row.items()}for k,row in d['tracks'].items()};keys=['end_flower_center']+[f'module{k}_flower_center'for k in range(1,5)]
train=[58,59,60,61,62];hold=[63,64]
def loc(p,k):
 x,y,z,t,s,r=p;return np.array([x+k*s*np.cos(t),y+k*r,z+k*s*np.sin(t)])
def res(p,ids):return np.concatenate([project(C[i],loc(p,k),target)-xy for k,key in enumerate(keys)for i,xy in tracks[key].items()if i in ids])
p0=[174.3,-4.80,516.54,2.25,1.4,.08]
p=least_squares(lambda p:res(p,train),p0,bounds=([173.4,-5.1,515.7,2.,.9,-.12],[175.2,-4.4,517.4,2.6,1.65,.16]),loss='soft_l1',f_scale=2.).x
points=np.array([loc(p,k)for k in range(5)]);print('row',p,'train',np.median(np.linalg.norm(res(p,train).reshape(-1,2),axis=1)),'hold',{i:np.median(np.linalg.norm(res(p,[i]).reshape(-1,2),axis=1))for i in hold},points)
fitbody={}
for k in ['end_outer_top_corner','end_near_top_corner','end_outer_base_corner']:
 a,e=fit({i:xy for i,xy in tracks[k].items()if i in train},target,1100);cc.F=1100;hh={i:float(np.linalg.norm(project(C[i],a,target)-xy))for i,xy in tracks[k].items()if i in hold};fitbody[k]={'xyz':a.tolist(),'trainMedianPx':float(np.median(list(e.values()))),'reserveRefinedPx':hh};print(k,a,fitbody[k])
resr={'parameters':p.tolist(),'flowerCenterXYZ':points.tolist(),'trainMedianPx':float(np.median(np.linalg.norm(res(p,train).reshape(-1,2),axis=1))),'disjointRefinedFrameErrorsPx':{i:np.linalg.norm(res(p,[i]).reshape(-1,2),axis=1).tolist()for i in hold},'body':fitbody,'limits':'Five observed red mound centroids fitted to common straight run with pitch and small grade slope. Flower centroids approximate visual features, not surveyed planter corners. Body rim/base at terminal end separately fit. Body square width and unobserved shell/foot dimensions inferred, no additional planters placed beyond five centers.'}
(O/'planter-row-fit-private.json').write_text(json.dumps(resr,indent=2))

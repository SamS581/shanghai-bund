from crop_context import *
import crop_context as cc
from scipy.optimize import least_squares
cc.F=1100;target=[176.,-5.1,518.2]
r=json.load(open(O/'planter-row-fit-private.json'));p=np.array(r['flowerCenterXYZ']);extra=json.load(open(O/'planter-extra-centers-private.json'))['rows'];points=np.array([extra[str(i)]['xyz']for i in [5,6,7]])
u=unit((p[1]-p[0])[[0,2]]);n=np.array([-u[1],u[0]])
# White lower shell exposed beneath three observed blooms, not floor.
obs={58:[[460,307],[431,296],[409,287]],59:[[427,328],[396,322],[367,317]],60:[[408,333],[376,327],[345,320]],61:[[392,342],[356,337],[323,335]]}
hold={63:[[353,357],[316,355],[277,351]]}
def loc(q,k):
 xy=points[k][[0,2]]+q[0]*u+q[1]*n;return np.array([xy[0],q[2]+k*q[3],xy[1]])
def res(q,rows):return np.concatenate([project(C[i],loc(q,k),target)-xy for i,p in rows.items()for k,xy in enumerate(p)])
q=least_squares(lambda q:res(q,obs),[0.,0.,-5.48,.04],bounds=([-.45,-.55,-5.85,-.1],[.45,.55,-5.10,.12]),loss='soft_l1',f_scale=2.).x
e=np.linalg.norm(res(q,obs).reshape(-1,2),axis=1);holdout=np.linalg.norm(res(q,hold).reshape(-1,2),axis=1)
print(q,e,holdout)
rr={'parameters':q.tolist(),'whiteShellBottomCandidateXYZ':[loc(q,k).tolist()for k in range(3)],'medianPx':float(np.median(e)),'disjointFrame63MedianPx':float(np.median(holdout)),'limits':'Actual source white shell bottom observations; position along shared row fixed, inferred lateral offset and base slope. Ground below black plinth not measured.'}
(O/'extra-base-fit-private.json').write_text(json.dumps(rr,indent=2))

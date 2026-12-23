"""Refine two 2026 camera estimates using actual cross-date feature matches,
limited geographic landmark constraints, and a hold-out subset."""
import numpy as np,json
from scipy.optimize import least_squares
from pathlib import Path
m=json.load(open('stereo-input/skyline-2026-matches.json'))[0];initial=json.load(open('stereo-input/skyline-calibration.json'))[:2]
P=np.c_[np.array(m['p'])/1.875,np.ones(len(m['p']))];Q=np.c_[np.array(m['q'])/1.875,np.ones(len(m['q']))]
geo=np.array([[817.2718,468,-218.8545],[1607.05286,492,347.28857],[1446.49533,632,462.26767],[817.2718,263,-218.8545],[817.2718,95,-218.8545]])
def vec(m):
 E=np.array(m['extrinsic']);K=np.array(m['intrinsic']);R=E[:3,:3];f=R[2];yaw=np.arctan2(-f[0],-f[2]);pitch=np.arcsin(f[1]);right=np.array([np.cos(yaw),0,-np.sin(yaw)]);up=np.cross(right,f);roll=np.arctan2(R[0]@up,R[0]@right);c=np.array(m['center'])
 return [yaw,pitch,roll,K[0,0],K[0,2],K[1,2],c[0],c[2]]
x0=np.concatenate([vec(i) for i in initial])
def cam(p):
 yaw,pitch,roll,f,cx,cy,x,z=p;co=np.cos;si=np.sin
 fr=np.array([-si(yaw)*co(pitch),si(pitch),-co(yaw)*co(pitch)]);r=np.array([co(yaw),0,-si(yaw)]);u=np.cross(r,fr);R=np.stack([r*co(roll)+u*si(roll),-u*co(roll)+r*si(roll),fr]);C=np.array([x,1.68,z]);K=np.array([[f,0,cx],[0,f,cy],[0,0,1.]])
 E=np.eye(4);E[:3,:3]=R;E[:3,3]=-R@C;return E,K,C
def geom(p):
 e1,k1,c1=cam(p[:8]);e2,k2,c2=cam(p[8:]);R=e2[:3,:3]@e1[:3,:3].T;t=e2[:3,:3]@(c1-c2)
 skew=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]])
 F=np.linalg.inv(k2).T@skew@R@np.linalg.inv(k1)
 return e1,k1,c1,e2,k2,c2,R,t,F
def sampson(F,p,q):
 fp=p@F.T;fq=q@F;return (q*fp).sum(1)/np.sqrt(np.maximum((fp[:,:2]**2).sum(1)+(fq[:,:2]**2).sum(1),1e-12))
rng=np.random.default_rng(2026);idx=rng.permutation(len(P));train=idx[:80];test=idx[80:]
pr=np.array([.035,.035,.025,75,35,50,12,20]*2)
def residual(p):
 e1,k1,c1,e2,k2,c2,R,t,F=geom(p);r=sampson(F,P[train],Q[train]);res=[r]
 for e,k,meta in [(e1,k1,initial[0]),(e2,k2,initial[1])]:
  q=geo@e[:3,:3].T+e[:3,3];xy=q@k.T;xy=xy[:,:2]/xy[:,2,None];res.append((xy-np.array(meta['obs'])).ravel()*.4)
 res.append((p-x0)/pr);return np.concatenate(res)
fit=least_squares(residual,x0,bounds=(x0-3*pr,x0+3*pr),loss='soft_l1',f_scale=1.2,max_nfev=500)
e1,k1,c1,e2,k2,c2,R,t,F=geom(fit.x)
for label,v in [('initial',geom(x0)[-1]),('optimized',F)]:
 print(label,'train median',np.median(abs(sampson(v,P[train],Q[train]))),'held out median',np.median(abs(sampson(v,P[test],Q[test]))),'held out p90',np.percentile(abs(sampson(v,P[test],Q[test])),90))
print('optimized camera centers',c1,c2,'baseline',np.linalg.norm(t))
p1=P@np.linalg.inv(k1).T;p2=Q@np.linalg.inv(k2).T
import cv2
tri=cv2.triangulatePoints(np.c_[np.eye(3),np.zeros(3)],np.c_[R,t],p1[:,:2].T,p2[:,:2].T);X=(tri[:3]/tri[3]).T;X2=X@R.T+t
v=(X[:,2]>0)&(X2[:,2]>0)
print('positive',v.sum(),'depth p10/50/90',np.percentile(X[v,2],[10,50,90]))
out={'E1':e1.tolist(),'K1':k1.tolist(),'C1':c1.tolist(),'E2':e2.tolist(),'K2':k2.tolist(),'C2':c2.tolist(),'R':R.tolist(),'t':t.tolist(),'baseline':float(np.linalg.norm(t)),'match_count':len(P),'heldout_count':len(test),'initial_holdout_median':float(np.median(abs(sampson(geom(x0)[-1],P[test],Q[test])))),'heldout_median':float(np.median(abs(sampson(F,P[test],Q[test])))),'heldout_p90':float(np.percentile(abs(sampson(F,P[test],Q[test])),90)),'points_positive':int(v.sum()),'p':P[v,:2].tolist(),'q':Q[v,:2].tolist(),'depthZ':X[v,2].tolist()}
Path('stereo-input/skyline-stereo-refined.json').write_text(json.dumps(out,indent=2)+'\n')

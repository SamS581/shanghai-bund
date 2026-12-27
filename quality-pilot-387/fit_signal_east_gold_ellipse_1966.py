"""Check whether a physical elliptic gold facade better explains both true
multi-view silhouette and direct feature reprojection than the fitted cylinder.
No novel whole-photo reserve colors are used."""
import numpy as np,json
from scipy.optimize import least_squares
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy
prior=json.load(open(O/'east-gold-cylinder-fit-public.json'));pairs=np.load(O/'east-training-triangulation-private.npz');rows=pairs['pairKeypoints'][:,:2];Q=pairs['observations'][:,:4].reshape(-1,2,2)
select=np.zeros(len(rows),bool)
for i,box in [(53,(740,367,801,530)),(77,(651,370,712,529))]:
 x0,y0,x1,y1=box
 for side in [0,1]:
  p=Q[:,side]/2;select|=(rows[:,side]==i)&(p[:,0]>=x0)&(p[:,0]<x1)&(p[:,1]>=y0)&(p[:,1]<y1)
R=rows[select];Q=Q[select];train=~np.isin(R,[50,71,83]).any(1);test=~train
ray=np.c_[(Q[:,0,0]+.5-2*cx)/(2*F),(Q[:,0,1]+.5-2*cy)/(2*F),np.ones(len(Q))]@A;orig=C[R[:,0]]
trainS=[r for r in prior['observations']if r['row']not in [50,71,83]];testS=[r for r in prior['observations']if r['row']in [50,71,83]]
def axes(p):return np.array([[np.cos(p[4]),-np.sin(p[4])],[np.sin(p[4]),np.cos(p[4])]])
def silhouette(p,rs):
 th=np.linspace(0,2*np.pi,360,endpoint=False);poly=np.c_[p[2]*np.cos(th),p[3]*np.sin(th)]@axes(p).T+p[:2]
 err=[]
 for q in rs:
  v=(np.c_[poly[:,0],np.full(len(poly),90),poly[:,1]]-C[q['row']])@A.T;x=v[:,0]/v[:,2]*F+cx-.5;err.extend([x.min()-q['left'],x.max()-q['right']])
 return np.array(err)
def reproj(p):
 R2=axes(p);o=(orig[:,[0,2]]-p[:2])@R2;d=ray[:,[0,2]]@R2;o=o/p[2:4];d=d/p[2:4];aa=(d*d).sum(1);bb=(o*d).sum(1);cc=(o*o).sum(1)-1
 det=bb*bb-aa*cc;tt=(-bb-np.sqrt(np.maximum(det,0)))/aa;good=(det>=0)&(tt>100);world=orig+tt[:,None]*ray;v=(world-C[R[:,1]])@A.T;pred=v[:,:2]/v[:,2,None]*(2*F)+[2*cx-.5,2*cy-.5];err=pred-Q[:,1];err[~good]=70
 return err,good
c=np.array(prior['worldCenterXZ']);r=prior['radiusMeters'];p0=np.r_[c,r,r,0.]
def residual(p):
 e,good=reproj(p);return np.r_[silhouette(p,trainS)*2.4,e[train].ravel()*.40,(p[2:4]-r)/20.]
lo=np.r_[c-30,15,15,-1.57];hi=np.r_[c+30,44,44,1.57]
opt=[]
for th in [-1.2,-.6,0,.6,1.2]:
 p=p0.copy();p[4]=th;p[2]*=1.05;p[3]*=.95;opt.append(least_squares(residual,p,bounds=(lo,hi),loss='soft_l1',f_scale=2,max_nfev=200))
p=min(opt,key=lambda q:q.cost).x
b,hb=reproj(p0);a,ha=reproj(p)
rep={'cylinderCenterXZ':c.tolist(),'cylinderRadius':r,'ellipseCenterXZ':p[:2].tolist(),'ellipseRadii':p[2:4].tolist(),'ellipseRotationRadians':float(p[4]),'featureFitPairs':int(train.sum()),'featureValidationPairs':int(test.sum()),'cylinderFeatureValidationMedianPixels':float(np.median(np.linalg.norm(b[test],axis=1))),'ellipseFeatureValidationMedianPixels':float(np.median(np.linalg.norm(a[test],axis=1))),'cylinderSilhouetteValidationMAE':float(abs(silhouette(p0,testS)).mean()),'ellipseSilhouetteValidationMAE':float(abs(silhouette(p,testS)).mean()),'ellipseValidationRayHitFraction':float(ha[test].mean()),'limits':'Training-camera pair and silhouette validation, actual whole-photo reserves not consulted. Candidate elliptical shape inferred and not yet rendered.'}
(O/'east-gold-ellipse-fit-public.json').write_text(json.dumps(rep,indent=2));print(rep)

"""Register actual existing mapped facade footprints to calibrated silhouettes
and direct image-feature correspondence. Preserve nonrectangular footprint
shape while fitting bounded translation, rotation and anisotropic scale.
Training-pair validation 50/71/83 is held apart; whole-photo reserves not read.
"""
import numpy as np,json
from scipy.optimize import least_squares
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy,W,H
old=json.load(open(O/'east-named-footprints-public.json'));pairs=np.load(O/'east-training-triangulation-private.npz');rows=pairs['pairKeypoints'][:,:2];pts=pairs['observations'][:,:4].reshape(-1,2,2)
specs={'gold':{'object':'solid east context 164970992','fit':'east-gold-cylinder-fit-public.json','boxes':{53:(740,367,801,530),77:(651,370,712,529)}},'bright-green':{'object':'solid east context 448242492','fit':'east-bright-green-prism-fit-public.json','boxes':{53:(668,385,718,530),77:(587,391,635,529)}}}
results=[]
def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
for name,spec in specs.items():
 prior=json.load(open(O/spec['fit']));vv=np.array(old[spec['object']]['verticesWorldBlender']);base=vv[np.isclose(vv[:,2],vv[:,2].min())][:,:2];base[:,1]*=-1
 # actual source order repeats adjacent base vertices (one pair per side)
 clean=[base[0]]
 for p in base[1:]:
  if np.linalg.norm(p-clean[-1])>1e-4:clean.append(p)
 poly=np.array(clean)
 if np.linalg.norm(poly[0]-poly[-1])<1e-4:poly=poly[:-1]
 center=poly.mean(0);u,ss,vec=np.linalg.svd(poly-center,full_matrices=False);local=(poly-center)@vec.T
 def transform(p):
  rot=np.array([[np.cos(p[2]),-np.sin(p[2])],[np.sin(p[2]),np.cos(p[2])]])
  return (local*p[3:5])@vec@rot.T+center+p[:2]
 # silhouette edges and native SIFT correspondence selection
 train=[q for q in prior['observations'] if q['row']not in [50,71,83]];test=[q for q in prior['observations'] if q['row']in [50,71,83]]
 select=np.zeros(len(rows),bool)
 for i,(x0,y0,x1,y1) in spec['boxes'].items():
  for side in [0,1]:
   p=pts[:,side]/2;select|=(rows[:,side]==i)&(p[:,0]>=x0)&(p[:,0]<x1)&(p[:,1]>=y0)&(p[:,1]<y1)
 R=rows[select];Q=pts[select];trainP=~np.isin(R,[50,71,83]).any(1);testP=~trainP
 ray=np.c_[(Q[:,0,0]+.5-2*cx)/(2*F),(Q[:,0,1]+.5-2*cy)/(2*F),np.ones(len(Q))]@A
 orig=C[R[:,0]];ray2=ray[:,[0,2]];origin2=orig[:,[0,2]]
 def silhouette(poly,obs):
  val=[]
  for q in obs:
   i=q['row'];w=np.c_[poly[:,0],np.full(len(poly),100),poly[:,1]];v=(w-C[i])@A.T;u=v[:,0]/v[:,2]*F+cx-.5;val.extend([u.min()-q['left'],u.max()-q['right']])
  return np.array(val)
 def reproject(poly):
  seg=np.roll(poly,-1,0)-poly;delta=poly[None,:,:]-origin2[:,None,:]
  den=cross(ray2[:,None,:],seg[None,:,:]);den=np.where(abs(den)<1e-9,1e-9,den)
  t=cross(delta,seg[None,:,:])/den;u=cross(delta,ray2[:,None,:])/den
  valid=(t>100)&(u>=0)&(u<=1);t=np.where(valid,t,np.inf).min(1);hit=np.isfinite(t)
  world=orig+np.where(hit,t,800)[:,None]*ray;v=(world-C[R[:,1]])@A.T;pred=v[:,:2]/v[:,2,None]*(2*F)+[2*cx-.5,2*cy-.5];e=pred-Q[:,1]
  e[~hit]=70 # physically missing ray should not disappear from objective
  return e,hit
 p0=np.r_[np.array(prior['worldCenterXZ'])-center,0,1,1];minimumScale=.48 if name=='bright-green' else .72;bounds=(np.r_[p0[:2]-55,-.30,minimumScale,minimumScale],np.r_[p0[:2]+55,.30,1.30,1.30])
 def residual(p):
  shape=transform(p);e,hit=reproject(shape);return np.r_[silhouette(shape,train)*1.7,e[trainP].ravel()*.35,p[2]*3,(p[3:]-1)*9]
 fits=[]
 for th in [-.15,0,.15]:
  p=p0.copy();p[2]=th
  fits.append(least_squares(residual,p,bounds=bounds,loss='soft_l1',f_scale=2,max_nfev=250))
 p=min(fits,key=lambda r:r.cost).x;shape=transform(p)
 base0=transform([0,0,0,1,1]);eb,hb=reproject(base0);ef,hf=reproject(shape)
 # Report prior actual mapped geometry, fitted geometry and training camera pair validation (not novel reserve).
 def stats(sh,obs):return float(np.abs(silhouette(sh,obs)).mean())
 q={'landmark':name,'oldMappedObject':spec['object'],'orderedFootprintVertices':len(poly),'fitRows':[q['row']for q in train],'validationRows':[q['row']for q in test],'fitFeaturePairs':int(trainP.sum()),'validationFeaturePairs':int(testP.sum()),'oldSilhouetteTrainingMAE':stats(base0,train),'newSilhouetteTrainingMAE':stats(shape,train),'oldSilhouetteValidationMAE':stats(base0,test),'newSilhouetteValidationMAE':stats(shape,test),'oldFeatureValidationMedianPixels':float(np.median(np.linalg.norm(eb[testP],axis=1))),'newFeatureValidationMedianPixels':float(np.median(np.linalg.norm(ef[testP],axis=1))),'validationRayHitFraction':float(hf[testP].mean()),'translationXZ':p[:2].tolist(),'rotationRadians':float(p[2]),'scaleAlongMappedAxes':p[3:5].tolist(),'mappedFootprintXZ':poly.tolist(),'transformedFootprintXZ':shape.tolist(),'visibleHeightRange':prior['estimatedVisibleFacadeHeightRange']}
 results.append(q);print({k:v for k,v in q.items()if k not in ['mappedFootprintXZ','transformedFootprintXZ']})
(O/'east-registered-upper-footprints-public.json').write_text(json.dumps({'limits':'Bounded registration of existing mapped footprint to actual native training silhouette and feature reprojection; still an inferred correction, not surveyed geometry. Whole reserve photos excluded.','objects':results},indent=2))

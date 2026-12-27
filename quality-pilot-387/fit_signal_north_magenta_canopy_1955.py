"""Visual roof apex and eave outline fit for the recurring magenta textile canopy.
Same-date training sources only. Do not conflate an adjacent illuminated trolley with
the umbrella center. Not structural engineering, no brand/identity reproduction."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-vendor-fixtures-1954';D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')
f=np.array([-.27,.025,-.962]);f/=np.linalg.norm(f);r=np.cross(f,[0,1.,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
origin=np.array([185.,500.]);t=np.array([.5707710618,.8211092467]);n=np.array([-.8211092467,.5707710618])
# Roof apex and left/right eave silhouette, careful picks on native 1400x1000
# projection remapped to same 840x600 calibration. Eaves vary with view.
obs={56:{'apex':[381,350],'left':[340,363],'right':[423,362]},59:{'apex':[332,332],'left':[311,338],'right':[355,338]},62:{'apex':[365,325.5],'left':[347,331],'right':[382,330]},65:{'apex':[400,322.5],'left':[388,327],'right':[412,327]},68:{'apex':[375,326.5],'left':[363,330],'right':[385,330]}}
def project(P,i):
 v=np.asarray(P)-D['C'][i];z=v@f
 return np.stack([419.5+432*(v@r)/z,299.5-432*(v@u)/z],axis=-1)
ground=-2.77
def points(p):
 q,d,h,drop,rad,yaw=p
 C=origin+q*t+d*n;peak=np.array([C[0],ground+h,C[1]]);ph=np.arange(8)*np.pi/4+yaw;V=np.stack([C[0]+rad*np.cos(ph),np.full(8,ground+h-drop),C[1]+rad*np.sin(ph)],axis=1)
 return peak,V,C
def fit(ids):
 def fun(p):
  peak,V,C=points(p);v=[]
  for i in ids:
   a=project(peak,i);b=project(V,i);le=b[np.argmin(b[:,0])];ri=b[np.argmax(b[:,0])]
   z=obs[i];v.extend(a-z['apex']);v.extend((le-np.array(z['left']))*.65);v.extend((ri-np.array(z['right']))*.65)
  return [*v,(p[2]-2.45)*1.0,(p[4]-1.40)*1.3]
 return least_squares(fun,[-6.5,-9.5,2.45,.35,1.35,0],bounds=([-10,-12,1.85,.12,.8,-.5],[-2.,-7.,2.8,.65,1.95,.5]),loss='soft_l1',f_scale=2.5).x
p=fit(obs);P,V,C=points(p);e=[];cv=[]
for i in obs:
 e.append(float(np.linalg.norm(project(P,i)-obs[i]['apex'])));pp,_,_=points(fit([j for j in obs if j!=i]));cv.append(float(np.linalg.norm(project(pp,i)-obs[i]['apex'])))
out={'limits':'Five training views, manually observed peak/eaves, bounded octagonal visual canopy. Ground height approximate existing deck, exact support and river rail clearance to verify. Stand separate from trolley; hidden lower structure inferred. No reserve fit.','observations':obs,'centerXZ':C.tolist(),'groundYApprox':ground,'peakY':float(P[1]),'heightM':float(p[2]),'dropM':float(p[3]),'radiusM':float(p[4]),'yawRad':float(p[5]),'trainApexMedianPx':float(np.median(e)),'leaveOneTrainingStationOutMedianPx':float(np.median(cv)),'trainApexPx':e,'crossValidationPx':cv}
(O/'magenta-canopy-visual-fit-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

"""Rigid horizontal registration of whole hotel shell, not a floating panel.
Fit source-only facade points to three actual render-visible facet segments.
No reserved photos or pixels. Preserve geometry and connected original building topology.
"""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-hotel-renderable-shell-1928'
F=json.load(open(O/'hotel-facet-endpoints-public.json'));R=json.load(open(J/'signal-hotel-facade-tracks-1918/hotel-track-public.json'));T=np.load(J/'signal-hotel-facade-tracks-1918/hotel-track-points-private.npz')['P']
L=json.load(open(J/'signal-hotel-window-relief-1923/hotel-relief-plan-public.json'))
C=np.asarray(L['wallCentreXZ']);t=np.array(L['alongXZ']);n=np.array(L['facingXZ']);B=np.stack([t,n],axis=1);A=(T[:,[0,2]]-C)@B
S=np.asarray([[f['vertices'][i][::2] for i in (0,1)] for f in F]);centre=S[0].mean(0);v=S[0,0]-S[0,1];theta=-np.arctan2(v[1],v[0])
def matrix(theta):return np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
def points(p,S=S):return (S-centre)@matrix(p[0]).T+centre+p[1:]
def dist(X,SS):
 a=SS[:,0];v=SS[:,1]-a;D=X[:,None]-a;h=np.clip(np.sum(D*v,axis=-1)/np.sum(v*v,axis=-1),0,1)
 return np.linalg.norm(D-h[...,None]*v,axis=-1)
valid=(T[:,1]>=35)&(T[:,1]<=64.3);idx0=np.array(R['planes'][0]['trackIndices']);is0=np.zeros(len(T),bool);is0[idx0]=True;is0&=valid
# Main plane fixed to existing dominant 14.7m front facet. Other points nearest
# among three connected existing facets, with lower weight and robust loss.
def residual(p,mask=valid):
 D=dist(A,points(p));r=np.where(is0,D[:,0],D.min(1));weights=np.where(is0,1.,.55)
 return np.r_[r[mask]*weights[mask],.03*p[1:],.3*p[0]]
initial=np.array([theta,-centre[0],-centre[1]])
fit=least_squares(residual,initial,loss='soft_l1',f_scale=.5,bounds=([-0.45,-12,-7],[.45,12,7]))
def stat(p):
 D=dist(A,points(p));q=np.where(is0,D[:,0],D.min(1));return {'n':int(valid.sum()),'mainN':int(is0.sum()),'mainMedianM':float(np.median(q[is0])),'main90M':float(np.percentile(q[is0],90)),'allMedianM':float(np.median(q[valid])),'all90M':float(np.percentile(q[valid],90))}
# K-fold leave partial complete tracks out in training point fit (not an independent
# camera test). Fixed main assignment remains one of geometric facade hypotheses.
rng=np.random.default_rng(1931);check=[]
for rep in range(6):
 ids=np.flatnonzero(valid);test=rng.choice(ids,size=max(8,len(ids)//4),replace=False);train=valid.copy();train[test]=False
 ff=least_squares(lambda p:residual(p,train),initial,loss='soft_l1',f_scale=.5,bounds=([-0.45,-12,-7],[.45,12,7]))
 old=dist(A[test],S);new=dist(A[test],points(ff.x));old=np.where(is0[test],old[:,0],old.min(1));new=np.where(is0[test],new[:,0],new.min(1))
 check.append({'testTrackCount':len(test),'oldMedianM':float(np.median(old)),'newMedianM':float(np.median(new)),'rotationDeg':float(np.degrees(ff.x[0])),'deltaUD':ff.x[1:].tolist()})
rep={'limits':'Rigid candidate fitted only to source training point tracks. Main plane association and original geometry are hypotheses; independent actual camera renders required before selection. Holds whole connected shell together; no free facade sheet. Rot/trans applies to all visible hotel objects; heights unchanged.','centreXZ':C.tolist(),'alongXZ':t.tolist(),'facingXZ':n.tolist(),'localPivotUD':centre.tolist(),'rotationDeg':float(np.degrees(fit.x[0])),'translationUD':fit.x[1:].tolist(),'originalFacetEndpointsUD':S.tolist(),'transformedFacetEndpointsUD':points(fit.x).tolist(),'previous':stat([0,0,0]),'directPlaneAlignment':stat(initial),'robustFit':stat(fit.x),'sourceTrackCrosschecks':check}
(O/'hotel-rigid-transform-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))

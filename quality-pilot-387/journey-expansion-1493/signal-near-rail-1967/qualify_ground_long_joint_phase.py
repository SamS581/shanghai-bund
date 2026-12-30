"""Source-only phase remap of EXISTING longitudinal grout coordinate.
No new edges, texture images, width/height/roughness, or physical geometry.
Freeze fit on split-qualified train lines; held dark center checks independent.
"""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-fourth-refined-deck-private.json'));V=np.asarray(D['vertices']).reshape(-1,31,3);UV=np.asarray(D['metricUV']).reshape(-1,31,2);st=np.linspace(D['stationStart'],D['stationEnd'],len(V));G=np.load('CP1371-ground-joint-train-private.npz');S=G['station'];C=G['cross'];W=G['world'];U=np.empty((len(S),len(C),2))
for k,s in enumerate(S):
 q=np.array([[np.interp(s,st,V[:,i,j])for j in range(3)]for i in range(31)]);u=np.array([[np.interp(s,st,UV[:,i,j])for j in range(2)]for i in range(31)]);side=q[-1,:2]-q[0,:2];side/=np.linalg.norm(side);x=(q[:,:2]-q[15,:2])@side
 for j in range(2):U[k,:,j]=np.interp(C,x,u[:,j])
F=json.load(open('CP1371-ground-joint-lines-frozen-train-private.json'));H=json.load(open('CP1371-ground-long-joint-held-private.json'));assert H['passLongHeld'] and not F['passTrain'];lines=[q for q in F['lines']if q['family']=='long'and q['qualified']]
N=json.load(open('CP1372-native-fourth-paving-material-audit-private.json'));assert len(N['materials'])==6 and N['deckSourceVerticesEqualWithinM']<.005
for m in N['materials']:
 ns={q['name']:q for q in m['nodes']};assert ns['Math.004']['operation']=='DIVIDE' and abs(ns['Math.004']['inputs'][1]['default']-1.2)<1e-6 and ns['Math.004']['inputs'][0]['links']==[dict(node='Separate XYZ',socket='Y')]
PER=1.2;rules=dict(minScale=.95,maxScale=1.05,maxPhaseShiftM=.35,minCoreTrainSamples=60,minCoreTrainLines=3,minCoreHeldViews=2,minCoreHeldPoints=24,maxCoreMedianResidualM=.03,maxCoreP90ResidualM=.08,minMedianImprovement=.70,sourceHeldCenterSearchRadiusSamples=2,minHeldDarkContrast=.008,uFeatherM=1.0,yFeatherM=.35)
points=[];target=[];allObs=[];prior=[]
for q in lines:
 ij=np.array([a['grid']for a in q['observations']]);y=U[ij[:,0],ij[:,1],1];k=int(round(np.median(y)/PER));pts=W[ij[:,0],ij[:,1],:2];points.extend(pts.tolist());target.extend([k*PER]*len(pts));allObs.extend([(q['index'],*x)for x in ij]);prior.extend(y.tolist())
points=np.asarray(points);target=np.asarray(target);prior=np.asarray(prior);origin=points.mean(0);X=np.c_[points-origin,np.ones(len(points))];fit=least_squares(lambda b:X@b-target,np.linalg.lstsq(X,target,rcond=None)[0],loss='soft_l1',f_scale=.025);coef=fit.x;scale=float(np.linalg.norm(coef[:2]));assert rules['minScale']<=scale<=rules['maxScale']
# Native metric U maps exact station. Common Y interval across all rows ensures
# nonzero weight never outside the source-supported cross-deck patch.
ulo=float(np.max(U[0,:,0]))+.02;uhi=float(np.min(U[-1,:,0]))-.02;ylo=float(U[:,0,1].max())+.02;yhi=float(U[:,-1,1].min())-.02
def smooth(a):
 a=np.clip(a,0,1);return a*a*(3-2*a)
def weight(u):
 return smooth((u[...,0]-ulo)/rules['uFeatherM'])*smooth((uhi-u[...,0])/rules['uFeatherM'])*smooth((u[...,1]-ylo)/rules['yFeatherM'])*smooth((yhi-u[...,1])/rules['yFeatherM'])
rawTarget=(W[:,:,:2]-origin)@coef[:2]+coef[2];w=weight(U);Y=U[:,:,1]+w*(rawTarget-U[:,:,1]);shift=Y-U[:,:,1]
assert np.max(abs(shift))<=rules['maxPhaseShiftM'] and np.all(shift[w==0]==0)
def seam(a):return abs((a+PER/2)%PER-PER/2)
def metrics(a,b):
 p=seam(a);c=seam(b);return dict(points=len(p),priorMedianM=float(np.median(p))if len(p)else None,priorP90M=float(np.quantile(p,.9))if len(p)else None,candidateMedianM=float(np.median(c))if len(c)else None,candidateP90M=float(np.quantile(c,.9))if len(c)else None,medianImprovement=1-float(np.median(c))/float(np.median(p))if len(p)and np.median(p)>0 else None)
obs=np.array(allObs);i,j=obs[:,1],obs[:,2];core=w[i,j]>.99;train=metrics(U[i,j,1][core],Y[i,j][core]);train['coreLines']=len(set(obs[core,0]))
trainPass=bool(train['points']>=rules['minCoreTrainSamples']and train['coreLines']>=rules['minCoreTrainLines']and train['candidateMedianM']<=rules['maxCoreMedianResidualM']and train['candidateP90M']<=rules['maxCoreP90ResidualM']and train['medianImprovement']>=rules['minMedianImprovement'])
# Frozen previously measured actual line phase. No held correction to fit.
HH=np.load('CP1371-ground-joint-holdout-private.npz');held=[]
for r,rec in zip(HH['rows'],H['held']):
 assert int(r)==rec['row'];a=HH['highpass'][list(HH['rows']).index(r)];marks=[]
 for L in rec['perLine']:
  for i,j,contrast in L['observations']:
   if w[i,j]<.99:continue
   js=np.arange(j-rules['sourceHeldCenterSearchRadiusSamples'],j+rules['sourceHeldCenterSearchRadiusSamples']+1);vals=a[i,js]
   if not np.isfinite(vals).all():continue
   k=int(js[np.argmin(vals)])
   if w[i,k]<.99 or not np.isfinite(a[i,k-4:k+5]).all():continue
   if a[i,k]-(a[i,k-4]+a[i,k+4])/2>-rules['minHeldDarkContrast']:continue
   marks.append([i,k])
 if marks:
  x=np.array(marks);ii,jj=x[:,0],x[:,1];m=metrics(U[ii,jj,1],Y[ii,jj])
 else:m=metrics(np.array([]),np.array([]))
 m.update(row=int(r),independentDarkMarks=marks,passHeld=bool(m['points']>=rules['minCoreHeldPoints'] and m['candidateMedianM']<=rules['maxCoreMedianResidualM'] and m['candidateP90M']<=rules['maxCoreP90ResidualM'] and m['medianImprovement']>=rules['minMedianImprovement']));held.append(m)
out=dict(rules=rules,periodM=PER,worldOriginXY=origin.tolist(),worldPhaseCoefficients=coef.tolist(),coordinateScale=scale,metricUVBounds=[ulo,uhi,ylo,yhi],uFeatherM=rules['uFeatherM'],yFeatherM=rules['yFeatherM'],maxPhaseShiftM=float(np.max(abs(shift))),outsideExactZero=bool(np.all(shift[w==0]==0)),fullCoreTexels=int((w>.99).sum()),trainAllExistingNativePhase=metrics(prior,target),trainCore=train,held=held,trainPass=trainPass,passSource=bool(trainPass and sum(q['passHeld']for q in held)>=rules['minCoreHeldViews']),limits='Only existing native longitudinal procedural coordinate phase aligned to source. Existing longitudinal1.2m, transverse0.61m, width/bump/texture/atlas/roughness/physical geometry unchanged; actual visual evaluation pending.')
Path('CP1372-ground-long-joint-phase-frozen-private.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k not in ('held','worldOriginXY','worldPhaseCoefficients')});print([{k:v for k,v in q.items()if k!='independentDarkMarks'}for q in held])

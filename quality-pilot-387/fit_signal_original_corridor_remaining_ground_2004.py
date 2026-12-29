"""Fit source-supported local ground planes across the remaining regions.
Reserve separate training-camera groups for each local depth fit, and mark
sections that lack independent source support as inferred. Use bounded
camera-height prior and exact earlier seam for continuity."""
import json,numpy as np,zipfile
from pathlib import Path
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C=np.array([q['cameraLocalM']for q in P])@B.T;ss=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,:2],axis=0),axis=-1))]
D=np.load(R/'original-corridor-remaining-ground-rail-source-private.npz');A=D['ground'];R0=D['rail'];prev=json.load(open(R/'original-corridor-fourth-refined-deck-private.json'));V=np.array(prev['vertices']).reshape(-1,31,3);s0=prev['stationEnd'];end=510.03;rs=np.arange(s0,end+.01,5.);rs=np.unique(np.r_[rs,end]);out=[];railOut=[]
for k,st in enumerate(rs):
 prior=float(np.interp(st,ss,C[:,2])-4.0);sel=(abs(A[:,3]-st)<3.8)&(A[:,4]>-5.0)&(A[:,4]<7.5);z=A[sel,2];q=A[sel];row=q[:,6].astype(int) if len(q) else np.array([],int);rec=dict(station=float(st),qualified=False,priorZ=prior,sampleCount=len(q),sourceViews=len(set(row)),centerZ=prior,crossSlope=0.,longitudinalSlope=0.)
 if k==0:rec.update(qualified=True,centerZ=float(np.interp(0.,[-1,1],[V[-1,15,2],V[-1,15,2]])),seamAnchor=True)
 elif len(q)>=100 and len(set(row))>=3:
  m=row%4!=0
  if m.sum()>=70 and (~m).sum()>=25 and len(set(row[m]))>=2:
   X=np.c_[q[:,3]-st,q[:,4],np.ones(len(q))];p0=np.array([0.,0.,prior]);f=least_squares(lambda x:X[m]@x-z[m],p0,loss='soft_l1',f_scale=.09,bounds=([-0.10,-0.10,prior-.5],[0.10,0.10,prior+.5])).x;er=abs(X[~m]@f-z[~m]);base=abs(prior-z[~m]);rec.update(heldTrainingSamples=int((~m).sum()),medianHeldResidualM=float(np.median(er)),priorMedianResidualM=float(np.median(base)),p90HeldResidualM=float(np.percentile(er,90)))
   if np.median(er)<.18 and np.percentile(er,90)<.42 and abs(f[2]-prior)<.40:
    rec.update(qualified=True,centerZ=float(f[2]),crossSlope=float(f[1]),longitudinalSlope=float(f[0]))
 # lateral bound provenance from ground evidence and probable rail cluster.
 if len(q)>40:rec['rightObservedM']=float(np.percentile(q[:,4],92))
 out.append(rec)
 m=(abs(R0[:,3]-st)<3.8)&(R0[:,4]<-1.6)&(R0[:,4]>-12)
 if m.sum()<25 or len(set(R0[m,6]))<2:continue
 p=R0[m];x=p[:,4];bins=np.arange(-12,-1.5,.30);c,_=np.histogram(x,bins);k0=int(np.argmax(c));mid=(bins[k0]+bins[k0+1])/2;u=abs(x-mid)<.65
 if u.sum()<16 or len(set(p[u,6]))<2:continue
 railOut.append(dict(station=float(st),lateralM=float(np.median(x[u])),records=int(u.sum()),views=len(set(p[u,6])),lateralSpreadM=float(np.percentile(x[u],90)-np.percentile(x[u],10))))
# Maintain exact adjacent deck seam; interpolate residual to the measured
# 4m camera prior only across short/long unobserved segments, label inferred.
known=[q for q in out if q['qualified']];assert len(known)>=5
ks=np.array([q['station']for q in known]);delta=np.array([q['centerZ']-q['priorZ']for q in known]);cross=np.array([q['crossSlope']for q in known])
for q in out:
 if not q['qualified']:
  q['centerZ']=float(q['priorZ']+np.interp(q['station'],ks,delta));q['crossSlope']=float(np.interp(q['station'],ks,cross));q['inferred']=True
rec=dict(sections=out,railClusters=railOut,qualifiedSections=len(known),inferredSections=len(out)-len(known),sourceGroundSamples=len(A),sourceRailSamples=len(R0),stationStart=s0,stationEnd=end,limits='Source-qualified local plane sections and inferred missing spans. Camera-height prior previously checked, not assumed survey. Rail clusters possible depth surfaces, sparse and not a measured continuous fence.')
(R/'original-corridor-remaining-ground-fits-private.json').write_text(json.dumps(rec,indent=2));print({k:v for k,v in rec.items()if k not in ('sections','railClusters')},'rail clusters',len(railOut))

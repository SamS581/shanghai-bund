"""Evaluate fixed training-only width taper using frozen source held marks.
Source width and center errors separate. No geometry/pose fit after held."""
import json,numpy as np,hashlib
from pathlib import Path
from scipy.spatial import ConvexHull
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);V=np.array(json.load((P/'magnolia-native-exact-mesh-material-private.json').open())['vertices']);f=P/'magnolia-frozen-taper-candidate-private.json';assert hashlib.sha256(f.read_bytes()).hexdigest()=='d4551627fe1dcfde9e06b5e8f8846ba9c1bb9c38171c1aff931c1f987596da82';D=json.load(f.open());Q=np.array(D['silhouetteVertices']);C={q['row']:q for q in json.load((P/'magnolia-holdout-cameras-private.json').open())};G=json.load((P/'magnolia-manual-held-grid-private.json').open());M=json.load((P/'magnolia-manual-held-marks-private.json').open());g=D['gate'];assert sorted(map(int,M))==sorted(g['heldRows']);out=[]
def project(v,c):
 a=(v-B@np.array(c['cameraLocalM']))@np.array(c['nativeFrame']).T;return np.array(c['principal'])+c['focal']*a[...,:2]/a[...,2:]
def bounds(poly,y):
 vals=[]
 for p,q in zip(poly,np.roll(poly,-1,axis=0)):
  if min(p[1],q[1])<=y<=max(p[1],q[1])and abs(p[1]-q[1])>1e-8:vals.append(p[0]+(y-p[1])*(q[0]-p[0])/(q[1]-p[1]))
 return min(vals),max(vals)
for r,mark in M.items():
 c=C[int(r)];assert c['role']=='holdout';a=project(V,c);b=project(Q,c);poly=a[ConvexHull(a).vertices];new=b[ConvexHull(b).vertices];rec=[]
 for z,ab in mark.items():
  y=next(q['y']for q in G[r]['scanlines']if q['z']==int(z));p0,p1=bounds(poly,y);q0,q1=bounds(new,y);l,h=ab;rec.append(dict(zM=int(z),scanY=y,sourceBounds=ab,nativeBounds=[p0,p1],candidateBounds=[q0,q1],nativeWidthError=abs((h-l)-(p1-p0)),candidateWidthError=abs((h-l)-(q1-q0)),nativeCenterError=abs((h+l-p1-p0)/2),candidateCenterError=abs((h+l-q1-q0)/2)))
 upper=[q for q in rec if q['zM']>=240];lower=[q for q in rec if q['zM']<240];e0=np.mean([q['nativeWidthError']for q in upper]);e1=np.mean([q['candidateWidthError']for q in upper]);out.append(dict(row=int(r),records=rec,upperNativeMaePx=float(e0),upperCandidateMaePx=float(e1),relativeReduction=float((e0-e1)/e0),lowerMeanWidthRegressionPx=float(np.mean([q['candidateWidthError']-q['nativeWidthError']for q in lower])),medianCenterRegressionPx=float(np.median([q['candidateCenterError']-q['nativeCenterError']for q in rec]))));print(r,np.round([e0,e1,(e0-e1)/e0,out[-1]['lowerMeanWidthRegressionPx'],out[-1]['medianCenterRegressionPx']],3))
eligible=[a for a in out if len(a['records'])>=g['minLevelsPerView']];e0=np.mean([a['upperNativeMaePx']for a in eligible]);e1=np.mean([a['upperCandidateMaePx']for a in eligible]);improved=sum(a['relativeReduction']>0 for a in eligible);passed=len(eligible)>=g['minimumEligibleViews']and improved>=g['minImprovedViews']and (e0-e1)/e0>=g['minMeanUpperWidthMaeReduction']and max(a['lowerMeanWidthRegressionPx']for a in eligible)<=g['maxLowerMeanWidthRegressionPx']and max(a['medianCenterRegressionPx']for a in eligible)<=g['maxMedianCenterResidualRegressionPx'];print('gate',len(eligible),improved,e0,e1,(e0-e1)/e0,passed)
(P/'magnolia-frozen-taper-held-validation-private.json').write_text(json.dumps(dict(views=out,eligibleViews=len(eligible),improvedViews=improved,upperNativeMaePx=float(e0),upperCandidateMaePx=float(e1),relativeReduction=float((e0-e1)/e0),passed=bool(passed),limits='Whole-photo held source projection width only; no actual rendering, no center or official height fitting. Native occlusion/material/ground must separately pass. Source yaw residuals retained.'),indent=2))

"""Fit one source-supported bowed rail bay, preserving the measured pier anchors.
Inputs are private calibrated training traces; reserved source marks evaluate the
locked fit, and are never used to select its height, extent, or control points.
"""
from pathlib import Path
import json, numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967')
def load(n):return json.loads((R/n).read_text())
D=load('original-corridor-fourth-refined-deck-private.json');P=load('original-corridor-fourth-pier-selected-private.json');A=load('original-corridor-middle-rail-bay-top-source-audit-private.json')
target=load('original-corridor-middle-rail-bay-target-private.json')
p0,p1=[next(x['shade']['station'] for x in P if x['name']==n) for n in ('B','C')]
lo,hi=p0+.8,p1-.8
Q=[q for q in A['crossSupportedStationBins'] if lo<q['station']<hi and q['independentViews']>=2]
x=np.array([lo]+[q['station'] for q in Q]+[hi]);y=np.array([0.]+[q['medianOffsetM'] for q in Q]+[0.]);assert np.all(np.diff(x)>0)
f=PchipInterpolator(x,y)
def correction(s):
 s=np.asarray(s);z=np.zeros_like(s,dtype=float);v=(s>lo)&(s<hi);z[v]=f(s[v]);return z
v=np.array(D['rail']);u=np.array(D['shore'])-v;u[:,2]=0;u/=np.linalg.norm(u,axis=1,keepdims=True);s=np.linspace(D['stationStart'],D['stationEnd'],len(v));offset=correction(s);assert np.max(abs(offset))<1.5
V=np.array(D['vertices']).reshape(-1,31,3);W=V+offset[:,None,None]*u[:,None,:]*np.maximum((15-np.arange(31))/15,0)[None,:,None]**2
assert np.array_equal(W[:,15:],V[:,15:]);assert np.array_equal(W[offset==0],V[offset==0]);assert np.array_equal(W[:,:,2],V[:,:,2])
# All original quads retain projected orientation; all center-to-shore widths positive.
def area(w):
 a=w[:-1,:-1,:2];b=w[1:,:-1,:2];c=w[1:,1:,:2];d=w[:-1,1:,:2]
 return np.cross(b-a,c-a)+np.cross(c-a,d-a)
a,b=area(V),area(W);assert np.all(a*b>0);ratio=abs(b/a);assert ratio.min()>.20
width=np.linalg.norm(W[:,0,:2]-W[:,15,:2],axis=1);assert width.min()>4
rec=dict(pierAnchors=[p0,p1],anchorStations=[lo,hi],fitStations=x.tolist(),fitOffsetM=y.tolist(),railStationSamples=s.tolist(),sampleOffsetM=offset.tolist(),outwardDirections=u.tolist(),trainingBins=Q,nominalTopHeightM=.97,topLean=.15,centerlineExact=True,unchangedInlandHalf=True,minAreaRatio=float(ratio.min()),maxAreaRatio=float(ratio.max()),minCenterToShoreWidthM=float(width.min()),maxOutwardCorrectionM=float(offset.max()),maxInwardCorrectionM=float(offset.min()),affectedSections=int(np.count_nonzero(offset)),limits='Single bay only. Training-photo trace fit onto previously measured deck and inferred rail-top height. No revised pier positions, no new lighting, no global revision.')
# Reserved observations are marked independently on the whole withheld photo before
# projecting either model. Compare source trace to the locked curve, in pixels.
C={q['row']:q for q in load('original-corridor-middle-rail-bay-holdout-cameras-private.json')};M=load('original-corridor-middle-rail-bay-holdout-top-traces-private.json')
B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);g=np.arange(lo-.45,hi+.45,.012);base=np.stack([np.interp(g,s,v[:,j]) for j in range(3)],-1);dir=np.stack([np.interp(g,s,u[:,j]) for j in range(3)],-1);a=base+.15*.97*dir+np.array([0,0,.97]);b=a+correction(g)[:,None]*dir
def proj(q,w):
 z=(w-np.asarray(q['cameraLocalM'])@B.T)@B@np.asarray(q['cameraFrame']).T
 return z[:,:2]/z[:,2,None]*q['focalPx']+q['principal'],z[:,2]
results=[];sheet=Image.new('RGB',(720,500*len(M)),'#2b2b2b');sd=ImageDraw.Draw(sheet)
for k,(row,lines) in enumerate(M.items()):
 q=C[int(row)];assert q['part']=='holdout';p0,z0=proj(q,a);p1,z1=proj(q,b);ok=(z0>0)&(z1>0);p0,p1=p0[ok],p1[ok]
 if len(p0)<2:continue
 pts=[]
 for line in lines:
  for x0,x1 in zip(line[:-1],line[1:]):
   x0,x1=np.array(x0),np.array(x1);N=max(2,int(np.linalg.norm(x1-x0)/3));pts.extend(x0+t*(x1-x0) for t in np.linspace(0,1,N,endpoint=False))
 pts=np.array(pts);d0=cKDTree(p0).query(pts)[0];d1=cKDTree(p1).query(pts)[0]
 result=dict(row=int(row),markedSamples=len(pts),priorMedianPx=float(np.median(d0)),candidateMedianPx=float(np.median(d1)),priorMeanPx=float(np.mean(d0)),candidateMeanPx=float(np.mean(d1)));results.append(result)
 im=Image.open(R/f'original-corridor-middle-rail-bay-{row}-holdout-source-private.jpg').convert('RGB');d=ImageDraw.Draw(im)
 for line in lines:d.line([tuple(z)for z in line],fill='#42ff74',width=5)
 for curve,col in ((p0,'#ff553c'),(p1,'#38baff')):
  valid=(abs(curve)<5000).all(1);d.line([tuple(z)for z in curve[valid]],fill=col,width=3)
 im.thumbnail((720,470));sheet.paste(im,(0,k*500+20));sd.text((5,k*500+3),f'Withheld {row}: green independent trace, red prior, blue locked training fit',fill='white')
rec['reservedTraceEvaluation']=results
(R/'original-corridor-middle-rail-bay-correction-prep-private.json').write_text(json.dumps(rec,indent=2));sheet.save(R/'original-corridor-middle-rail-bay-reserved-trace-proof-private.jpg',quality=94)
print({k:v for k,v in rec.items() if k not in ('railStationSamples','sampleOffsetM','outwardDirections','fitStations','fitOffsetM','trainingBins','pierAnchors','anchorStations')})

"""Fit actual repeated source grout centerlines with split-training corroboration.
No image texture transfer; physical thickness/roughness not inferred from color.
Whole-photo held source check separate."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=np.load('CP1371-ground-joint-train-private.npz');V=Z['world'];A=Z['highpass'];M=Z['median'];count=Z['counts']
# Fixed approximate train-only line search windows: long family across observed
# 18m patch, transverse family within the clean central stone panel.
rules=dict(groupIndices=[[0,2,4,6,8],[1,3,5,7]],maxGroupCenterDifferenceSamples=2,minSplitHighpassContrast=.008,minTotalSamples=20,maxMedianLineResidualM=.045,maxP90LineResidualM=.10,minLongSpanM=5,minCrossSpanM=2,minimumHeldWholeViews=2,minimumHeldPointsPerFamily=40,minimumHeldNegativeFraction=.60,minimumHeldMedianContrast=.008,minimumLongLines=3,minimumCrossLines=4)
groups=[]
for ii in rules['groupIndices']:
 z=A[ii];g=np.nanmedian(z,axis=0);g[np.isfinite(z).sum(0)<2]=np.nan;groups.append(g)
valid=np.isfinite(M)&(count>=3)
bands=json.load(open(R/'original-corridor-middle-paving-continuous-band-fit-private.json'))['selected']
for q in bands:
 v=V[:,:,:2]@q['normal'];lo,hi=sorted(q['edgeOffsets']);valid&=~((v>lo-.20)&(v<hi+.20))
proof=Image.open('CP1371-ground-joint-train-color-private.png').convert('RGB');draw=ImageDraw.Draw(proof)
def candidate(family,index):
 pts=[];obs=[]
 if family=='long':
  # Along seam y decreases slightly with station; manual initial source windows.
  center=[37,84,132,180][index];xs=np.arange(65,660,5)
  windows=[(int(x),float(center-.013*x))for x in xs]
 else:
  # Cross seams run diagonally in the deck parameter grid, but world fit
  # decides their physical orientation, not source pixels.
  x0=314+24*index;ys=np.arange(12,184,4)
  windows=[(int(y),float(x0+.075*(y-38)))for y in ys]
 for fixed,center in windows:
  shifts=np.arange(max(5,int(round(center))-5),min((V.shape[1] if family=='long' else V.shape[0])-5,int(round(center))+6))
  if len(shifts)<6:continue
  i=np.full(len(shifts),fixed) if family=='long'else shifts;j=shifts if family=='long'else np.full(len(shifts),fixed)
  # Each candidate needs valid aggregate and both independently sampled groups.
  ok=valid[i,j]&np.isfinite(groups[0][i,j])&np.isfinite(groups[1][i,j])
  if ok.sum()<4:continue
  idx=np.flatnonzero(ok);a=int(idx[np.argmin(groups[0][i[idx],j[idx]])]);b=int(idx[np.argmin(groups[1][i[idx],j[idx]])]);a0=shifts[a];b0=shifts[b]
  if abs(a0-b0)>rules['maxGroupCenterDifferenceSamples']:continue
  v=int(round((a0+b0)/2));ii,jj=(fixed,v)if family=='long'else(v,fixed)
  if not valid[ii,jj]:continue
  contrasts=[]
  for g in groups:
   shoulder=np.array([g[ii,jj-4],g[ii,jj+4]])if family=='long'else np.array([g[ii-4,jj],g[ii+4,jj]])
   if not np.isfinite(shoulder).all() or not np.isfinite(g[ii,jj]):break
   contrasts.append(float(g[ii,jj]-shoulder.mean()))
  if len(contrasts)!=2 or max(contrasts)>-rules['minSplitHighpassContrast']:continue
  pts.append(V[ii,jj,:2]);obs.append(dict(grid=[ii,jj],groupContrast=contrasts,groupDistanceSamples=int(abs(a0-b0))))
 if len(pts)<rules['minTotalSamples']:return dict(family=family,index=index,samples=len(pts),qualified=False,reason='support')
 a=np.asarray(pts);center=a.mean(0);_,_,vv=np.linalg.svd(a-center,full_matrices=False);n=vv[-1];angle=np.arctan2(n[1],n[0]);offset=np.median(a@n)
 def residual(x):n=np.array([np.cos(x[0]),np.sin(x[0])]);return a@n-x[1]
 fit=least_squares(residual,[angle,offset],loss='soft_l1',f_scale=.025);n=np.array([np.cos(fit.x[0]),np.sin(fit.x[0])]);off=fit.x[1];e=np.abs(residual(fit.x));t=np.array([-n[1],n[0]]);span=float(np.ptp(a@t));med=float(np.median(e));p90=float(np.quantile(e,.9));ok=med<=rules['maxMedianLineResidualM']and p90<=rules['maxP90LineResidualM']and span>=rules['minLongSpanM'if family=='long'else'minCrossSpanM']
 for q in obs:draw.point(tuple(q['grid']),fill='#33ff77'if ok else'#ff5511')
 return dict(family=family,index=index,samples=len(a),normal=n.tolist(),offset=float(off),spanM=span,medianResidualM=med,p90ResidualM=p90,medianContrast=float(np.median([z for q in obs for z in q['groupContrast']])),qualified=bool(ok),observations=obs)
allLines=[candidate('long',i)for i in range(4)]+[candidate('cross',i)for i in range(6)]
summary={}
for f in ['long','cross']:
 q=[x for x in allLines if x['family']==f and x['qualified']]
 if len(q)>=2:
  n=np.array(q[0]['normal']);offsets=[]
  for x in q:
   sign=1 if np.dot(n,x['normal'])>0 else -1;offsets.append(x['offset']*sign)
  # Offsets are evaluated at a common neighborhood origin to avoid adding
  # apparent spacing from small independently fitted angle differences.
  origin=np.median(V.reshape(-1,3)[:,:2],axis=0);offs=[]
  for x in q:
   nn=np.array(x['normal']);sign=1 if nn@n>0 else -1;offs.append(sign*(x['offset']-origin@nn))
  spacing=np.diff(sorted(offs))
 else:spacing=[]
 summary[f]=dict(qualifiedLines=len(q),adjacentSpacingM=[float(x)for x in spacing],medianSpacingM=float(np.median(spacing))if len(spacing)else None)
out=dict(rules=rules,lines=allLines,summary=summary,passTrain=bool(summary['long']['qualifiedLines']>=rules['minimumLongLines']and summary['cross']['qualifiedLines']>=rules['minimumCrossLines']),limits='Observed dark grout line centers only; no physical joint width/depth, roughness, albedo or direct photo texture claim.')
Path('CP1371-ground-joint-lines-frozen-train-private.json').write_text(json.dumps(out,indent=2));proof.save('CP1371-ground-joint-lines-train-proof-private.png');print(summary);print([(q['family'],q['index'],q['samples'],q.get('spanM'),q.get('medianResidualM'),q['qualified'])for q in allLines]);print('TRAIN PASS',out['passTrain'])

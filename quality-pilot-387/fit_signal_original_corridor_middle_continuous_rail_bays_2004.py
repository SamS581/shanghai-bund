"""Two localized physical rail bow candidates from source-only contrast sweep.
Training fit is locked before read/evaluation of separate reserved scores.
Exact physical lamp-pier anchors stay unchanged; prior CP1285 bay stays intact.
"""
import json,numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=np.load(R/'original-corridor-middle-continuous-rail-top-sweep-private.npz');S=Z['station'];O=Z['offsets'];T=Z['train'];C=Z['count'];N=Z['support'];M=Z['median'];score=np.where(C>=3,N/np.maximum(C,1)*np.clip(np.nan_to_num(M)+.2,0,1),0)
P={r:json.loads((R/f'original-corridor-{r}-pier-selected-private.json').read_text())for r in ('third','fourth')}
def pier(r,n):return next(q['shade']['station']for q in P[r]if q['name']==n)
bays=[('third-fourth',pier('third','G'),pier('fourth','A')),('fourth',pier('fourth','D'),pier('fourth','E'))]
fit=[];offset=np.zeros_like(S);zero=int(np.argmin(abs(O)))
for label,pa,pb in bays:
 lo,hi=pa+.80,pb-.80;I=np.where((S>lo)&(S<hi))[0];assert len(I)>50
 # Dynamic-program track source contrast with a continuous prior-anchored curve.
 # A weak prior penalty favors smaller deviations in unsupported intervals; no
 # negative excursion larger than 0.45m, no abrupt (unphysical) per-step shift.
 valid=(O>=-.45)&(O<=2.02);F=score[I]-.025*abs(O[None]);F[:,~valid]=-1.e5
 K=len(O);dp=np.full((len(I),K),-1.e8);back=np.zeros((len(I),K),np.int32);cost=.95*(O[:,None]-O[None,:])**2;cost[abs(O[:,None]-O[None,:])>.226]=1.e6
 dp[0]=F[0]-6.*O**2
 for i in range(1,len(I)):
  q=dp[i-1,:,None]-cost;j=q.argmax(0);dp[i]=F[i]+q[j,np.arange(K)];back[i]=j
 ix=int(np.argmax(dp[-1]-6.*O**2));path=[]
 for i in range(len(I)-1,-1,-1):path.append(ix);ix=back[i,ix]
 path=O[np.array(path[::-1])];sm=median_filter(path,size=7,mode='nearest')
 # Median-width control intervals, then shape-preserving interpolation with
 # exact zero anchors. The resulting mesh does not copy pixel-level noise.
 g=np.arange(lo+.35,hi-.15,.5);v=np.array([np.median(sm[abs(S[I]-x)<.27])for x in g]);n=np.r_[lo,g,hi];w=np.r_[0.,v,0.];f=PchipInterpolator(n,w);off=f(S[I]);offset[I]=off
 jj=np.argmin(abs(O[None]-off[:,None]),axis=1);sup=N[I,jj];contrast=score[I,jj];base=score[I,zero];sel=abs(off)>.25
 if not sel.any():continue
 fit.append(dict(label=label,physicalPierStations=[pa,pb],anchorStations=[lo,hi],fitStations=n.tolist(),fitOffsetM=w.tolist(),maxOutwardM=float(off.max()),maxInwardM=float(off.min()),trainingSupportedStations=int((sup[sel]>=3).sum()),changedStationCount=int(sel.sum()),medianDarkVotes=float(np.median(sup[sel])),medianTrainingScorePrior=float(np.median(base[sel])),medianTrainingScoreCandidate=float(np.median(contrast[sel]))))
# Reserved contrast is evaluated only now, after training fit locked.
H=Z['holdout'];Hrows=Z['holdoutRows'];results=[]
for q in fit:
 lo,hi=q['anchorStations'];I=np.where((S>lo)&(S<hi)&(abs(offset)>.25))[0];J=np.argmin(abs(O[None]-offset[I,None]),axis=1);photos=[]
 for row,a in zip(Hrows,H):
  x=a[I,zero];y=a[I,J];ok=np.isfinite(x)&np.isfinite(y)
  if ok.sum()<12:continue
  photos.append(dict(wholePhotoRow=int(row),pairedStationSamples=int(ok.sum()),priorMedianContrast=float(np.median(x[ok])),candidateMedianContrast=float(np.median(y[ok])),medianContrastGain=float(np.median(y[ok]-x[ok])),fractionImproved=float(np.mean(y[ok]>x[ok]))))
 q['reservedPhotos']=photos;q['qualified']=len(photos)>=2 and sum(p['medianContrastGain']>.02 and p['fractionImproved']>.55 for p in photos)>=2 and q['trainingSupportedStations']>=.7*q['changedStationCount']
 print(q['label'],'shift',q['maxOutwardM'],q['maxInwardM'],'support',q['trainingSupportedStations'],q['changedStationCount'], 'qualified',q['qualified'],photos)
# Source-only display of physical hypothesis heatmap, lock fitted red curve.
a=np.stack([np.clip(score*2,0,1),np.clip(N/4,0,1),np.clip(np.nan_to_num(-M),0,1)],-1);im=Image.fromarray((a.transpose(1,0,2)*255).astype('uint8')).resize((930,250));d=ImageDraw.Draw(im)
for q in fit:
 lo,hi=q['anchorStations'];I=np.where((S>=lo)&(S<=hi))[0];line=[(float(i)*930/len(S),(float(np.argmin(abs(O-offset[i])))+.5)*250/len(O))for i in I];d.line(line,fill='#ff5555',width=2)
im.save(R/'original-corridor-middle-continuous-rail-top-fit-proof-private.jpg',quality=94)
rec=dict(bays=fit,trainRows=len(Z['trainRows']),heldoutRows=len(Hrows),limits='Training-only contrast/smoothness fit; separate reserved photo contrast validation, not final actual image accuracy. No physical mesh applied yet.')
(R/'original-corridor-middle-continuous-rail-top-fit-private.json').write_text(json.dumps(rec,indent=2))

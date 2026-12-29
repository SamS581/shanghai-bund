"""Training-only metric appearance spectrum from manually unobstructed neutral
water patches. Withheld whole-photo patch statistics checked separately.
The source establishes spatial brightness statistics, NOT wave height/phase."""
import json,numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=np.load(R/'original-corridor-middle-water-metric-patches-private.npz');A=json.loads((R/'original-corridor-middle-water-metric-clean-windows-private.json').read_text());step=.025
def stats(key,box):
 rgb=Z[key].astype(float)/255.;x0,y0,x1,y1=box;I=rgb[y0:y1,x0:x1];g=I@np.array([.2126,.7152,.0722]);hp=g-gaussian_filter(g,10.);h,w=g.shape;window=np.hanning(h)[:,None]*np.hanning(w)[None,:];sp=np.abs(np.fft.fft2(hp*window))**2;fy=np.fft.fftfreq(h,d=step);fx=np.fft.fftfreq(w,d=step);X,Y=np.meshgrid(fx,fy);rad=np.hypot(X,Y);mask=(rad>=.6)&(rad<=12);weight=sp*mask
 # Broad spectral energy; exclude DC, very low scene gradient, and unreliable
 # subpixel high frequencies. A metric spatial brightness proxy only.
 freq=rad[mask];p=weight[mask];order=np.argsort(freq);cum=np.cumsum(p[order]);medianF=float(freq[order][np.searchsorted(cum,.5*cum[-1])]);wave=1./medianF
 # Surface image gradient orientation in calibrated tangent/outward frame.
 cov=np.array([[np.sum(weight*X*X),np.sum(weight*X*Y)],[np.sum(weight*X*Y),np.sum(weight*Y*Y)]])/max(weight.sum(),1.e-15);ev,V=np.linalg.eigh(cov);major=V[:,-1];angle=float(np.arctan2(major[1],major[0]));ratio=float(np.sqrt(ev[-1]/max(ev[0],1.e-15)))
 fractions=[]
 for lo,hi in ((.6,1.5),(1.5,3),(3,6),(6,12)):fractions.append(float(weight[(rad>=lo)&(rad<hi)].sum()/max(weight.sum(),1.e-15)))
 return dict(key=key,pixels=int(h*w),medianRGB=np.median(I.reshape(-1,3),axis=0).tolist(),highpassStd=float(np.std(hp)),medianWavelengthM=wave,gradientAnisotropy=ratio,gradientMajorAngleRad=angle,freqBandFractions=fractions)
T=[stats(k,v)for k,v in A['train'].items()];H=[stats(k,v)for k,v in A['holdout'].items()]
def agg(Q):
 m=lambda k:float(np.median([q[k]for q in Q]));ang=np.array([q['gradientMajorAngleRad']for q in Q]);theta=float(.5*np.arctan2(np.sin(2*ang).mean(),np.cos(2*ang).mean()))
 return dict(patches=len(Q),medianWavelengthM=m('medianWavelengthM'),medianGradientAnisotropy=m('gradientAnisotropy'),meanAxialGradientDirectionRad=theta,medianHighpassStd=m('highpassStd'),medianRGB=np.median([q['medianRGB']for q in Q],axis=0).tolist(),medianFreqBandFractions=np.median([q['freqBandFractions']for q in Q],axis=0).tolist())
tr=agg(T);he=agg(H);rec=dict(train=tr,holdout=he,trainPatches=T,holdoutPatches=H,qualifiedScaleAgreement=bool(abs(np.log(tr['medianWavelengthM']/he['medianWavelengthM']))<.45),qualifiedAnisotropyAgreement=bool(abs(np.log(tr['medianGradientAnisotropy']/he['medianGradientAnisotropy']))<.5),limits='Source-only metric plane assumed -3.45m; brightness spectrum of observed dynamic water, no wave height/normals/phase/current recovered. Reserve data evaluation only; no fitting to holdout.')
(R/'original-corridor-middle-water-metric-spectrum-private.json').write_text(json.dumps(rec,indent=2));print(tr);print(he);print(rec['qualifiedScaleAgreement'],rec['qualifiedAnisotropyAgreement'])

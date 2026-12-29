"""Original procedural 2D stochastic water height fields with source-calibrated
spatial brightness spectrum. Inferred plausible ripple RMS slope, not measured
wave height/phase; periodic textures combined at nonharmonic world scales."""
import numpy as np,json
from PIL import Image
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');A=json.loads((R/'original-corridor-middle-water-conditioned-spectrum-private.json').read_text());assert A['qualifiedScaleAgreement']and A['qualifiedAnisotropyAgreement'];target=np.asarray(A['train']['medianFreqBandFractions']);target/=target.sum();angle=A['train']['meanAxialGradientDirectionRad'];ani=A['train']['medianGradientAnisotropy'];amps=float(np.clip(2*(ani*ani-1)/(ani*ani+1),0,.6));rng=np.random.default_rng(1300);size=1024;records=[];bands=np.asarray(A["freqBandsCyclesPerM"]);scale=float(A["trainingMedianScale"])
for ii,period in enumerate((9.7*scale,15.3*scale)):
 step=period/size;fy=np.fft.fftfreq(size,step);fx=np.fft.rfftfreq(size,step);X,Y=np.meshgrid(fx,fy);k=np.hypot(X,Y);theta=np.arctan2(Y,X);direction=np.sqrt(np.maximum(.2,1+amps*np.cos(2*(theta-angle))));white=np.fft.rfft2(rng.normal(size=(size,size)));F=np.zeros_like(white)
 # Set slope energy by source brightness-proxy frequency bands, not height
 # energy. Different phases are freshly generated, never measured.
 for j,(lo,hi) in enumerate(zip(bands[:-1],bands[1:])):
  mask=(k>=lo)&(k<hi);q=white*direction*mask;energy=np.sum(abs(q)**2*(2*np.pi*k)**2);F+=q*np.sqrt(target[j]/max(energy,1.e-15))
 h=np.fft.irfft2(F,s=(size,size));gy,gx=np.gradient(h,step);rms=float(np.sqrt(np.mean(gx*gx+gy*gy)));h*=.085/rms;gy,gx=np.gradient(h,step);limit=float(np.max(abs(h)));norm=np.clip(.5+.5*h/limit,0,1);Image.fromarray(np.round(norm*65535).astype(np.uint16)).save(R/f'original-corridor-middle-water-conditioned-wave-{ii}-height.png')
 # Directional slope brightness proxy to break the existing optical streak
 # layers, centered at 0.5. It is not calibrated reflection radiometry.
 mod=np.clip(.5+.18*gy/max(float(gy.std()),1.e-9),0,1);Image.fromarray(np.round(mod*65535).astype(np.uint16)).save(R/f'original-corridor-middle-water-conditioned-wave-{ii}-modulation.png')
 records.append(dict(index=ii,periodM=period,size=size,heightRangeM=2*limit,heightRMSM=float(h.std()),slopeRMS=float(np.sqrt(np.mean(gx*gx+gy*gy))),modulationMean=float(mod.mean()),generatedPhase=True))
rec=dict(conditionalDatumM=A["conditionalDatumM"],fields=records,slopeSpectrumTarget=target.tolist(),sourceMedianWavelengthM=A['train']['medianWavelengthM'],sourceGradientAnisotropy=ani,assumedRmsSlope=.085,limits='Original stochastic inferred ripples with training brightness-spectrum slope proxy; height amplitude and phase are illustrative physically plausible values, not recovered wave dynamics.')
(R/'original-corridor-middle-water-conditioned-wave-field-metadata-private.json').write_text(json.dumps(rec,indent=2));print(rec)

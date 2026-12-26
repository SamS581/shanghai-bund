"""Continuous random-phase physical water-height texture candidates.
Source world-metric radiance correlation is a spatial-scale prior, not
actual measured wave heights or wavelengths. Broad random directional
spectra avoid periodic hand-drawn sinusoidal stripes; two different
periods and axes will be blended in the shader. Actual independent
water source and translated views required.
"""
from pathlib import Path
import json,numpy as np
from scipy import fft
from PIL import Image,ImageDraw
import hashlib
p=Path('quality-pilot-387/metric-river-1127/route-spectrum-1466');o=p/'heightfields-1467';o.mkdir(exist_ok=True);D=json.load(open(p/'route-spectrum-1466-public.json'));Q=D['groupStats'];fit=Q['fit']['near'];res=Q['reserve']['near'];assert fit['cameraGroups']>=25 and res['cameraGroups']>=10
base=np.array([fit['medianCorrelationM'][k]for k in ('cross','along')]);reserve=np.array([res['medianCorrelationM'][k]for k in ('cross','along')]);rel=np.abs(base-reserve)/np.maximum(base,.01);assert max(rel)<.30,(base,reserve)
ratio=float(np.clip(base[1]/base[0],.70,1.70));# Radiance structure orientation may depend on reflection angle, so broad
# metric anisotropy is safer than strong source-angle matching.
axis=float(np.pi/2 if ratio>=1 else 0.);anis=max(ratio,1/ratio);fund=float(np.clip(4*np.sqrt(base[0]*base[1]),.32,1.35));N=1024;rows=[];proof=Image.new('RGB',(1024,548),'#222');g=ImageDraw.Draw(proof)
for j,L in enumerate((32.,43.7)):
 rng=np.random.default_rng(1467+j*313);a=rng.standard_normal((N,N),dtype=np.float32);F=fft.rfft2(a,workers=1)
 fy=fft.fftfreq(N,d=L/N).astype('f4')[:,None];fx=fft.rfftfreq(N,d=L/N).astype('f4')[None,:];k=np.sqrt(fx*fx+fy*fy);ang=np.arctan2(fy,fx);wavevec=axis+np.pi/2+(.21 if j else -.16);dirGain=np.exp(np.clip((anis-1)*.85,0,.65)*np.cos(2*(ang-wavevec))).astype('f4');safe=np.maximum(k,1e-7);field=np.zeros((N,N),'f4');bands=[]
 # Random field height amplitudes, chosen for RMS slope not measured wave
 # amplitude. Three broad scale families leave short wave glints and
 # long water body undulation, continuous phase and no exact recurring crest.
 for period,spread,slope in [(fund*.40,.38,.042),(fund,.46,.096),(fund*2.5,.52,.055)]:
  f0=1./period;env=np.exp(-.5*(np.log(safe/f0)/spread)**2).astype('f4')*dirGain;env[k<.04]=0;env[k>12]=0;v=fft.irfft2(F*env,s=(N,N),workers=1).astype('f4');gx=(np.roll(v,-1,1)-np.roll(v,1,1))/(2*L/N);gy=(np.roll(v,-1,0)-np.roll(v,1,0))/(2*L/N);rms=float(np.sqrt(np.mean(gx*gx+gy*gy)));v*=slope/max(rms,1e-7);field+=v;bands.append({'nominalPeriodPriorM':period,'inferredRmsSlopeContribution':slope,'logBandWidth':spread})
 field-=field.mean();gx=(np.roll(field,-1,1)-np.roll(field,1,1))/(2*L/N);gy=(np.roll(field,-1,0)-np.roll(field,1,0))/(2*L/N);slope=float(np.sqrt(np.mean(gx*gx+gy*gy)));field*=.12/max(slope,1e-8);gx*=.12/max(slope,1e-8);gy*=.12/max(slope,1e-8);span=float(np.max(field)-np.min(field));origin=float(np.min(field));encoded=np.uint16(np.clip((field-origin)/span*65535+.5,0,65535));f=o/f'water-height-{j}-1467.png';Image.fromarray(encoded).save(f,compress_level=5)
 # Recompute decoded height slope, test periodic power map's finite
 # central differences and no discontinuity at domain boundary.
 dec=np.asarray(Image.open(f),'f4')/65535*span+origin;dx=(np.roll(dec,-1,1)-np.roll(dec,1,1))/(2*L/N);dy=(np.roll(dec,-1,0)-np.roll(dec,1,0))/(2*L/N);boundary=np.r_[abs(dec[:,0]-dec[:,-1]),abs(dec[0]-dec[-1])];inside=np.r_[abs(np.diff(dec,axis=0)).ravel(),abs(np.diff(dec,axis=1)).ravel()]
 rows.append({'heightFile':f.name,'sha256':hashlib.file_digest(f.open('rb'),'sha256').hexdigest(),'periodM':L,'resolution':N,'texelM':L/N,'heightSpanM':span,'inferredHeightStdM':float(dec.std()),'inferredSlopeRMS':float(np.sqrt(np.mean(dx*dx+dy*dy))),'slopeP90':float(np.quantile(np.hypot(dx,dy),.9)),'meanBoundaryDeltaM':float(boundary.mean()),'meanInteriorDeltaM':float(inside.mean()),'bands':bands})
 n=np.stack([-dx,-dy,np.ones_like(dx)],-1);n/=np.linalg.norm(n,axis=-1,keepdims=True);vis=np.uint8(np.clip((n*.5+.5)*255,0,255));im=Image.fromarray(vis).resize((512,512));proof.paste(im,(j*512,0));g.text((j*512+4,515),f'Actual computed metric normal projection: {L:.1f}m period, 1024²',fill='white')
rep={'sourceFitCameraGroups':fit['cameraGroups'],'sourceGeometryReserveCameraGroups':res['cameraGroups'],'fitNearRadianceCorrelationM':base.tolist(),'reserveNearRadianceCorrelationM':reserve.tolist(),'independentRelativeScaleDifference':rel.tolist(),'metricAnisotropyRatioAlongCross':ratio,'inferredFundamentalPeriodM':fund,'fields':rows,'blendWeights':[.8,.6],'limits':'Actual computed continuous random-phase height/normal texture, not source photo, measured water heights or wavelength. Source native metric radiance-scale prior and inferred RMS slope only. Need actual independently withheld water appearance comparison, day/night translated views and future animation design.'};(o/'water-heightfields-1467-public.json').write_text(json.dumps(rep,indent=2));proof.save(o/'computed-normal-fields-1467-private.jpg',quality=94);print({k:v for k,v in rep.items()if k!='fields'},flush=True)

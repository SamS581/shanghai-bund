"""Prepare sampled continuous gravity/capillary wave evolution of the
source-scale random heightfield. Physically motivated deep-water
dispersion with 16s frequency quantization for seamless loop; direction
gently broad. Inferred dynamics, no measured river velocity or actual
reference sequence. Exact common texture encoding across time, no
per-frame gain/phase jump. Preview phases only, not a realtime release.
"""
import json,numpy as np,hashlib
from pathlib import Path
from PIL import Image,ImageDraw
from scipy import fft
p=Path('quality-pilot-387/metric-river-1127/route-spectrum-1466/heightfields-1467');o=p/'motion-1470';o.mkdir(exist_ok=True);D=json.load(open(p/'water-heightfields-1467-public.json'));period=16.;times=[0.,.35,.70];rows=[];proof=Image.new('RGB',(3*384,2*410),'#222');g=ImageDraw.Draw(proof)
for j,q in enumerate(D['fields']):
 N=q['resolution'];L=q['periodM'];span=q['heightSpanM'];a=np.asarray(Image.open(p/q['heightFile']),'f4')/65535*span;a-=a.mean();H=fft.rfft2(a,workers=1);ky=2*np.pi*fft.fftfreq(N,d=L/N).astype('f4')[:,None];kx=2*np.pi*fft.rfftfreq(N,d=L/N).astype('f4')[None,:];k=np.hypot(kx,ky);omega=np.sqrt(9.81*k+(.072/1000)*k**3);# Distinct broad propagation axes to avoid synchronized texture shifts.
 theta=.30 if j==0 else -.42;direction=np.sign(kx*np.cos(theta)+ky*np.sin(theta));freq=np.rint(omega*period/(2*np.pi))*2*np.pi/period;freq*=direction;freq[0,0]=0
 # Nyquist line can violate real conjugate symmetry; remove negligible
 # highest-frequency content (well beyond the qualified source scales).
 H[:,-1]=0;H[N//2,:]=0
 frames=[fft.irfft2(H*np.exp(1j*freq*t),s=(N,N),workers=1).astype('f4')for t in times+[period]];lo=float(min(x.min()for x in frames));hi=float(max(x.max()for x in frames));s=hi-lo
 phaseRows=[]
 for i,(t,v) in enumerate(zip(times,frames)):
  f=o/f'water-height-{j}-t{i}-1470.png';Image.fromarray(np.uint16(np.clip((v-lo)/s*65535+.5,0,65535))).save(f,compress_level=5)
  dx=(np.roll(v,-1,1)-np.roll(v,1,1))/(2*L/N);dy=(np.roll(v,-1,0)-np.roll(v,1,0))/(2*L/N);n=np.stack([-dx,-dy,np.ones_like(v)],-1);n/=np.linalg.norm(n,axis=-1,keepdims=True);vis=np.uint8(np.clip((n*.5+.5)*255,0,255));im=Image.fromarray(vis).resize((384,384));proof.paste(im,(i*384,j*410));g.text((i*384+4,j*410+386),f'computed physical spectral phase {t:.2f}s | {L:.1f}m',fill='white')
  phaseRows.append({'timeS':t,'file':f.name,'sha256':hashlib.file_digest(f.open('rb'),'sha256').hexdigest(),'heightStdM':float(v.std()),'slopeRMS':float(np.sqrt(np.mean(dx*dx+dy*dy))),'correlationWithT0':float(np.corrcoef(frames[0].ravel(),v.ravel())[0,1])})
 rows.append({'fieldIndex':j,'periodM':L,'sharedHeightSpanM':s,'originalStaticHeightSpanM':span,'numericLoopClosureRMSErrorM':float(np.sqrt(np.mean((frames[-1]-frames[0])**2))),'phase0DifferenceRMSErrorM':float(np.sqrt(np.mean((frames[0]-a)**2))),'phaseRows':phaseRows})
rep={'loopPeriodS':period,'previewPhasesS':times,'fields':rows,'limits':'Inferred deep-water gravity/capillary dispersion on computed random-phase heightfields, quantized loop. Exact continuous mathematical phase model, three preview texture frames only. No observed velocity, wave trajectory or actual video comparison; real-time animation future.'};(o/'spectral-motion-1470-public.json').write_text(json.dumps(rep,indent=2));proof.save(o/'computed-motion-phases-1470-private.jpg',quality=93);print(rep,flush=True)

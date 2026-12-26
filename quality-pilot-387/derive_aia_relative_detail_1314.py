"""Derive seamless relative façade detail (not directly emissive pasted
photography) from the corrected source-facing AIA atlas. Remove broad
exposure/haze variations in the training-only atlas, taper unsupported
pixels to neutral, preserve modest observed high-frequency texture.
Window bands are estimated from masked source correlations when stable."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter,gaussian_filter1d,distance_transform_edt
p=Path('quality-pilot-387/north-context-mapillary-1214/aia-day-1294');d=p/'day-atlas-1304';out=p/'relative-detail-1314';out.mkdir(exist_ok=True);J=json.load(open(d/'atlas-1304-public.json'));rows=[];F=np.arange(30,61,.25);proof=Image.new('RGB',(1000,380),'#333')
for i,z in enumerate(J['rows']):
 im=np.asarray(Image.open(d/z['file']).convert('RGBA'),'f4')/255;mask=im[...,3]>.5;H,W=mask.shape
 # Linearize real source values before deriving local contrast; normalized
 # reflectance variation only, never copying the camera exposure/glare.
 col=np.where(im[...,:3]<=.04045,im[...,:3]/12.92,((im[...,:3]+.055)/1.055)**2.4)
 den=gaussian_filter(mask.astype('f4'),[13,8]);blur=gaussian_filter(col*mask[...,None],[13,8,0])/np.maximum(den[...,None],.001)
 ratio=np.clip(col/np.maximum(blur,.03),.77,1.23)
 # Distance taper removes edge patches and transparency. This texture uses
 # non-color data; 0.5 denotes no change in the physical base color.
 dist=distance_transform_edt(mask);weight=np.clip(dist/18,0,1)**1.5;weight*=mask&(den>.52);detail=.5*(1+.50*weight[...,None]*(ratio-1));A=np.uint8(np.clip(detail,0,1)*255+.5)
 fn=z['file'].replace('-rgba','-relative');Image.fromarray(A).save(out/fn)
 lum=col@np.array([.2126,.7152,.0722]);n=mask.sum(1);valid=n>=max(5,int(W*.10));t=(np.arange(H)+.5)/H;y=np.full(H,np.nan);y[valid]=(lum*mask).sum(1)[valid]/n[valid];rhythm=None
 if valid.sum()>=130:
  yy=np.interp(t,t[valid],y[valid]);r=(yy-gaussian_filter1d(yy,22))*valid*np.sqrt(n/max(n.max(),1));amp=[float(abs(np.sum(r*np.exp(-2j*np.pi*f*t)))) for f in F];k=int(np.argmax(amp));rhythm={'repeatCount':float(F[k]),'periodM':182.04245698670743/float(F[k]),'peakToMedian':float(amp[k]/max(np.median(amp),1e-8))}
 rows.append({'face':z['face'],'file':fn,'sourceSupportedTexels':int(mask.sum()),'featheredTexels':int((weight>.05).sum()),'maxAbsLinearModulation':float(abs(detail*2-1).max()),'rowPeriodCandidate':rhythm})
 pic=Image.fromarray(A);pic.thumbnail((240,350));proof.paste(pic,(i*250,0));ImageDraw.Draw(proof).text((i*250+3,352),'face '+str(z['face'])+' relative detail',fill='white')
rows.sort(key=lambda z:z['face']);r=[q['rowPeriodCandidate']['repeatCount'] for q in rows if q['rowPeriodCandidate'] and q['rowPeriodCandidate']['peakToMedian']>2.2];selected=None
if len(r)>=2 and np.ptp(r)<5:selected=float(np.median(r))
rep={'rows':rows,'trainingSourcePaletteSRGB':J['observedFacadePaletteSRGB'],'selectedBandRepeatCount':selected,'inferredFallbackBandCount':44,'limits':'High-pass relative linear color variation only; alpha feathered to neutral (no emitting source patch). Source directional lighting unmeasured, physical base palette inferred. Periodogram candidate only if two faces agree; fallback approximate.'};(out/'relative-1314-public.json').write_text(json.dumps(rep,indent=2));proof.save(out/'relative-1314-proof-private.jpg',quality=93);print(rep,flush=True)

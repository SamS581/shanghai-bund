"""Calibrate stone stripe appearance using matched actual downward training
renders and observed source pixels, fixed source-only geometry and masks.
No held-out image used. Per-band inferred physical RGB multipliers."""
import json,numpy as np
from pathlib import Path
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;D=json.load(open(R/'south-corrected-deck-stripe-profiles-private.json'));G=json.load(open(R/'south-native-pavement-atlas-private.json'));C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs=json.load(open(R/'corrected-deck-close-training-camera-private.json'));center=np.asarray(D['center']);F=np.asarray(D['forward']);U=np.asarray(D['side']);plane=np.asarray(G['plane']);out={};base=[]
def lin(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
for q in cs:
 i=q['row'];assert q['part']=='training';w,h=q['resolution'];src=np.asarray(Image.open(R/f'corrected-deck-close-training{i}-private.jpg').convert('RGB')).astype(float)/255;im=np.asarray(Image.open(R/f'corrected-deck-close-training{i}-geometry-actual-private.png').convert('RGB')).astype(float)/255;y,x=np.mgrid[:h,:w];ray=np.stack([((x+.5)-q['principal'][0])/q['focalPx'],((y+.5)-q['principal'][1])/q['focalPx'],np.ones_like(x)],-1)@np.array(q['cameraFrame']);ray=ray[...,[0,2,1]]*[1,-1,1];c=C[i][[0,2,1]]*[1,-1,1];den=ray[...,2]-ray[...,:2]@plane[:2];num=(c[:2]-center)@plane[:2]+plane[2]+.07-c[2];t=np.divide(num,den,out=np.zeros_like(den),where=abs(den)>1e-8);P=c+t[...,None]*ray;along=(P[...,:2]-center)@F;side=(P[...,:2]-center)@U
 v=src.mean(-1);ch=src.max(-1)-src.min(-1);valid=(t>0)&(t<34)&(abs(side)<4.5)&(along>D['startAlong']+.4)&(along<D['startAlong']+D['length']-.4)&(v>.27)&(v<.78)&(ch<.14)&(im.mean(-1)>.15)&(im.mean(-1)<.82)&(im.max(-1)-im.min(-1)<.18)
 anyband=np.zeros_like(valid);near=np.zeros_like(valid);this={}
 for k,b in enumerate(D['stripes']):
  dist=np.abs(along-b['centerM']-b['slope']*side);a=valid&(dist<b['widthM']/2-.065);flank=valid&(dist>b['widthM']/2+.12)&(dist<b['widthM']/2+.6);anyband|=dist<b['widthM']/2+.12;near|=flank
  if a.sum()<150 or flank.sum()<150:continue
  # Matched source-only robust stripe/nearby target; actual renderer prior
  # must agree on neutral pavement before a color correction is derived.
  source=np.median(src[a],axis=0);render=np.median(im[a],axis=0);sf=np.median(src[flank],axis=0);rf=np.median(im[flank],axis=0)
  rr=np.clip(lin(source)/np.maximum(lin(render),.035),.45,1.3);this[k]=dict(row=i,bandPixels=int(a.sum()),flankPixels=int(flank.sum()),sourceEncoded=source.tolist(),renderEncoded=render.tolist(),sourceFlank=sf.tolist(),renderFlank=rf.tolist(),ratio=rr.tolist());base.append(np.clip(lin(sf)/np.maximum(lin(rf),.035),.65,1.4));print(k,this[k],flush=True)
 for k,q0 in this.items():out.setdefault(k,[]).append(q0)
for k,b in enumerate(D['stripes']):
 q=out.get(k,[])
 if len(q)<2:b['calibrated']=False;continue
 ratios=np.array([v['ratio']for v in q]);b['physicalColorMultiplier']=float(np.clip(np.median(ratios.mean(-1))**.82,.48,1.0));b['trainingCalibration']=q;b['calibrated']=True
D['stripes']=[b for b in D['stripes']if b.get('calibrated')];D['flankMaterialRatio']=float(np.clip(np.median(np.asarray(base).mean(-1))**.65,.8,1.25));D['limits']='Calibrated source-appearance approximation from actual training-only downward physical renders and 3-view stripe profile. Independent source photo comparison required.';assert D['stripes'];(R/'south-corrected-deck-calibrated-stripes-private.json').write_text(json.dumps(D,indent=2));print('stripe factors',[b['physicalColorMultiplier']for b in D['stripes']],'flank factor',D['flankMaterialRatio'],flush=True)

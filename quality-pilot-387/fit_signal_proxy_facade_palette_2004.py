"""Robust observed per-face palette fit on training-only whole-scene
ray-verified samples, calibrated against matched actual training renders.
Conserve existing physical relief and use a bounded color correction."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={q['row']:q for q in json.load(open(R/'northern-west-extended-camera-private.json'))};D=json.load(open(R/'northern-proxy-facade-face-audit-private.json'));Q=np.load(R/'northern-proxy-facade-training-rays-private.npz');faces=Q['face'];rows=Q['rows'];cols=Q['rgb'];pts=Q['world'];train=[56,68,46,80];images={i:np.asarray(Image.open(R/f'proxy-palette-train-{i}-actual-private.png').convert('RGB')).astype(float)/255 for i in train};out={}
def lin(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
for k,d in D.items():
 if not d['material'].startswith('1651 mapped facade proxy'):continue
 ix=faces==int(k);r=rows[ix];v=cols[ix];p=pts[ix];rr=[j for j in np.unique(r) if (r==j).sum()>=3];allv=np.array([np.median(v[r==j],axis=0)for j in rr])
 if len(allv)<4:continue
 med=np.median(allv,axis=0);err=np.sqrt(np.mean((allv-med)**2,-1));good=err<.055
 if good.sum()<4 or good.mean()<.65:continue
 accepted=set(np.array(rr)[good]); obs=[];renders=[];sources=[]
 for i in train:
  if i not in accepted:continue
  q=cs[i];assert q['part']=='training';m=r==i;V=p[m][:,[0,2,1]]*[1,1,-1];vv=(V-C[i])@np.array(q['cameraFrame']).T;uv=(np.asarray(q['principal'])+q['focalPx']*vv[:,:2]/vv[:,2,None])*.5-.5;im=images[i];pix=np.stack([map_coordinates(im[:,:,j],[uv[:,1],uv[:,0]],order=1,mode='nearest')for j in range(3)],-1);sv=v[m];valid=(pix.mean(-1)>.075)&(pix.mean(-1)<.9)&(sv.mean(-1)>.15)&(sv.mean(-1)<.83)
  if valid.sum()<3:continue
  target=np.median(sv[valid],axis=0);prior=np.median(pix[valid],axis=0)
  if np.linalg.norm(target-prior)>.75:continue
  obs.append(target);renders.append(prior);sources.append(i)
 if len(obs)<2:continue
 target=np.median(obs,axis=0);prior=np.median(renders,axis=0);ratio=np.clip(lin(target)/np.maximum(lin(prior),.025),.6,1.8)**.65
 # Ratio adjusts existing physically shaded linear material color without
 # replacing texture/shaded windows. Do not prescribe night photometry.
 err0=float(np.mean(abs(target-prior)))
 if err0<.022:continue
 out[k]=dict(**d,acceptedTrainingViews=len(accepted),renderTrainingViews=sources,observedMedian=target.tolist(),renderMedian=prior.tolist(),boundedColorRatio=ratio.tolist(),trainingInitialRGBError=err0)
assert len(out)>5
(R/'northern-proxy-source-palette-fit-private.json').write_text(json.dumps(dict(faces=out,limits='Robust dusk training-only approximate per-face material tint inferred from corroborated source colors and matched physical training renders; not exact albedo or unobserved facade detail.'),indent=2))
print('qualified palette faces',len(out),'support source samples',sum(q['samples']for q in out.values()),'training matched median error',float(np.median([q['trainingInitialRGBError']for q in out.values()])),flush=True)

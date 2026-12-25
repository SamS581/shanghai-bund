"""Approximate diffuse reflectance from static corroborated source atlas.
Remove spatially smooth illumination, preserve actual stone microtexture,
joint pattern and class-based warm/cool chromaticity. No image inpainting or
source generation. All atlas sources were training-only."""
import json,numpy as np,cv2
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387');asset=Path('release382/Full-scene');out=p/'paving-albedo-440';out.mkdir(exist_ok=True);m=json.load(open(asset/'scene-manifest.json'));pat={a['tile']:a for a in json.load(open(p/'paving-patterns.json'))['tiles']}
native=m['nativePavingDetail'].copy()
for t in ['08','09']:
 r=json.load(open(p/'ground-detail-414'/f'{t}-report.json'));native.append({'tile':'tile-'+t,'file':str(p/'ground-detail-414'/f'{t}-paving-15mm-sharp.png'),'boundsXZ':r['boundsXZ'],'texelM':.015})
def lin(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
def srgb(a):return np.where(a<=.0031308,a*12.92,1.055*np.maximum(a,0)**(1/2.4)-.055)
def inputs(q,kind):
 f=asset/q['file'] if not Path(q['file']).is_absolute() and not q['file'].startswith('quality-pilot-387/') else Path(q['file'])
 return f,kind+'-'+q['tile']+'.png'
def estimate(q,kind):
 f,name=inputs(q,kind);im=np.asarray(Image.open(f).convert('RGBA'));rgb=lin(im[...,:3].astype('f4')/255);a=im[...,3].astype('f4')/255;h,w=a.shape;bounds=q['boundsXZ'];x= bounds[0]+(np.arange(w,dtype='f4')+.5)*(bounds[2]-bounds[0])/w;z=bounds[1]+(np.arange(h,dtype='f4')+.5)*(bounds[3]-bounds[1])/h
 r=pat[q['tile']];phase=(z[:,None]-r['slopeDzDx']*x[None,:])/r['pitchM']-r['phaseCenter']+.5;band=np.abs(phase-np.floor(phase)-.5)<r['bandWidthFraction']*.5
 Y=np.maximum(rgb@np.array([.2126,.7152,.0722],dtype='f4'),.002);logY=np.log(Y);valid=(a>.70)&(Y>.025)&(Y<.85);ch=rgb/Y[...,None]
 # Robust class-specific chroma; measured material tint instead of neutral gray.
 bases=[];colors=[]
 for c in [False,True]:
  s=valid&(band==c)
  if s.sum()<300:s=valid
  b=float(np.median(logY[s]));v=np.median(ch[s],axis=0);v=v/np.dot(v,[.2126,.7152,.0722]);bases.append(b);colors.append(v)
 # Normalize broad illumination after removing the measured stripe contrast.
 # Masked robust Gaussian at ~0.7m, downsampled for efficiency. Texture
 # residual retains actual edges/joints but not broad photographed lamp glow.
 expected=np.where(band,bases[1],bases[0]).astype('f4');delta=np.clip(logY-expected,-.75,.75);weight=np.float32(valid)
 scale=4 if min(w,h)>500 else 2;small=(max(1,w//scale),max(1,h//scale));A=cv2.resize(weight,small,interpolation=cv2.INTER_AREA);L=cv2.resize(delta*weight,small,interpolation=cv2.INTER_AREA);texel=(bounds[2]-bounds[0])/w;sig=max(2.,.70/texel/scale)
 F=cv2.GaussianBlur(L,(0,0),sig);S=cv2.GaussianBlur(A,(0,0),sig);light=cv2.resize(F/np.maximum(S,.025),(w,h),interpolation=cv2.INTER_LINEAR)
 residue=np.clip(delta-light,-.52,.48);# class color ratio, subtle actual local chromatic variation
 C=np.where(band[...,None],np.array(colors[1],dtype='f4'),np.array(colors[0],dtype='f4'));C=C*.85+np.clip(ch,C*.75,C*1.25)*.15
 # Dusk camera radiance is not absolute albedo. Preserve measured class
 # median; scale modestly to approximate material reflectance. No emission.
 albedo=np.clip(np.exp(expected+residue)[...,None]*C*1.10,.004,.82);outim=np.dstack([np.uint8(np.clip(np.rint(srgb(albedo)*255),0,255)),im[...,3]]);Image.fromarray(outim).save(out/name,compress_level=3)
 r0={'tile':q['tile'],'kind':kind,'file':str(out/name),'sourceFile':q['file'],'validPixels':int(valid.sum()),'lightMedianLinear':float(np.exp(bases[0])),'darkMedianLinear':float(np.exp(bases[1])),'lightChroma':colors[0].tolist(),'darkChroma':colors[1].tolist(),'illuminationLogStd':float(np.std(light[valid])),'residualLogStd':float(np.std(residue[valid]))}
 print(r0,flush=True);return r0
rows=[estimate(q,'coherent') for q in m['coherentPavement']['tiles']]+[estimate(q,'native') for q in native]
(out/'manifest.json').write_text(json.dumps({'tiles':rows,'limits':'Approximate diffuse albedo from training-only photographic atlas using class-conditioned low-frequency illumination removal; not independently surveyed albedo. No invented fill or emissive source textures.'},indent=2))

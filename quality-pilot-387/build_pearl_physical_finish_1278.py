"""Physically modeled Pearl sphere materials based on native close-source
glass bands and repeated lower porthole observations. Current illumination
is NOT baked from 2017. Deterministic UV reflectance/roughness/metal masks;
only corroborated source glass chroma variation used at low weight.
Unobserved panel detail and phase explicitly inferred, not exact scan."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
p=Path('quality-pilot-387/north-context-mapillary-1214/historic-opposite-1269');d=p/'physical-finish-1278';d.mkdir(exist_ok=True);ring=json.load(open(p/'pearl-porthole-ring-1277-public.json'));N=ring['candidateFullCircumferenceCount'];lat0=ring['medianLatitudeRad'];assert N==28
W,H=2048,1024;u=(np.arange(W)+.5)/W;v=(np.arange(H)+.5)/H;U,V=np.meshgrid(u,v);L=np.pi*(.5-V);Phi=2*np.pi*U;rr=np.random.default_rng(1278);rows=[]
def softBand(a,b,edge=.018):
 return np.clip((L-a)/edge,0,1)*np.clip((b-L)/edge,0,1)
def local_noise(sigma):
 z=rr.normal(size=(H,W)).astype('f4');z=gaussian_filter(z,sigma=(sigma,sigma),mode='wrap');return z/max(z.std(),1e-6)
for name,radius in [('upper',21.6),('lower',24.)]:
 # Muted neutral concrete is a modeled diffuse palette, not directly
 # exposure-calibrated historic appearance. Stable red glazing strongly
 # indicated by native source. Band limits are conservative approximations.
 base=np.zeros((H,W,3),'f4')+np.array([.60,.59,.57],'f4')
 base+=.008*local_noise(1.3)[...,None]+.015*local_noise(11)[...,None]
 rough=np.full((H,W),.78,'f4');metal=np.full((H,W),.03,'f4')
 if name=='lower':g=softBand(-.39,.45);band=softBand(-.35,.07);edges=softBand(.07,.13)+softBand(.42,.47)+softBand(-.42,-.37)
 else:g=softBand(-.30,.38);band=softBand(-.22,.10);edges=softBand(.10,.16)+softBand(.35,.40)+softBand(-.33,-.28)
 panels=44;f=U*panels;fy=(L+.5)*9.;fu=f-np.floor(f);fr=fy-np.floor(fy);diag=np.minimum(np.abs(fu-fr),np.abs(fu-(1-fr)));seam=np.maximum((diag<.028).astype('f4'),(fr<.032).astype('f4'))*.78
 # Real source has triangular glazing subdivisions; exact panel count not measured.
 value=rr.uniform(.86,1.14,size=(36,panels+1));ix=np.floor(f).astype(int)%panels;iy=(np.floor(fy).astype(int)+18)%36;variation=value[iy,ix];glass=np.array([.51,.22,.27],dtype='f4')+band[...,None]*np.array([.13,.065,.08],'f4');glass*=variation[...,None];glass*=1-.20*seam[...,None];base=base*(1-g[...,None])+glass*g[...,None];rough=rough*(1-g)+(.30+.05*local_noise(3))*g;metal=metal*(1-g)+.36*g
 # Native observed chroma contributes subtle variation only in reliable red
 # glass. Never transfer the source's support columns, sky or cast shadows.
 tex=np.asarray(Image.open(p/'sphere-atlas-1276'/(name+'-observed-rgba.png')).convert('RGBA'),'f4')/255;tex=cv2.resize(tex,(W,H),interpolation=cv2.INTER_LINEAR);alpha=tex[...,3];chroma=tex[...,0]-tex[...,1];eligible=(alpha>.8)&(chroma>.13)&(g>.85)
 bg=gaussian_filter(chroma,(5,5));detail=np.clip(chroma-bg,-.08,.08);base[...,0]+=detail*eligible*.12;base[...,1]-=detail*eligible*.055
 edges=np.clip(edges,0,1);base=base*(1-edges[...,None]*.6)+np.array([.24,.22,.22],'f4')*edges[...,None]*.6;rough=rough*(1-edges*.6)+.42*edges*.6
 if name=='lower':
  # 28 repeated round apertures follows measured angular pitch. Exact
  # rotational phase not established; choose a fixed deterministic phase.
  phase=.014;theta=np.mod(Phi-phase+np.pi/N,2*np.pi/N)-np.pi/N;distance=np.sqrt(((L-lat0)*radius)**2+(theta*np.cos(lat0)*radius)**2)
  hole=np.clip((.53-distance)/.045,0,1);rim=np.clip((.69-distance)/.06,0,1)-hole;rim=np.clip(rim,0,1);base=base*(1-hole[...,None])+np.array([.15,.12,.13],'f4')*hole[...,None];base=base*(1-rim[...,None]*.42)+np.array([.30,.26,.26],'f4')*rim[...,None]*.42;rough=rough*(1-hole)+.30*hole;metal=metal*(1-hole)+.30*hole
 else:hole=np.zeros((H,W),'f4')
 diffuse=np.uint8(np.clip(base,0,1)*255+.5);Image.fromarray(diffuse).save(d/(name+'-diffuse.png'))
 orm=np.stack([np.clip(1.-.3*hole,0,1),np.clip(rough,.12,.95),metal],-1);Image.fromarray(np.uint8(orm*255+.5)).save(d/(name+'-orm.png'))
 rows.append({'sphere':name,'textureSize':[W,H],'modeledTriangularPanelRhythm':panels,'sourceChromaDetailPixels':int(eligible.sum()),'modeledPortholeCount':N if name=='lower' else 0,'portholeLatitudeRad':lat0 if name=='lower' else None,'modeledPortholeRadiusM':.53 if name=='lower' else None,'limits':'Known fixed sphere radii, inferred material parameters and phase; 28 approx lower aperture count measured via source angular pitch.'})
(d/'finish-1278-public.json').write_text(json.dumps({'rows':rows,'limits':'Physically shaded style reconstruction from close historic source geometry, not photometric material scanning or new actual render. Current day/night material validation pending.'},indent=2))
print(rows)

"""Source color variation for fixed small display faces, using native training panoramas.
Reject non-warm pixels, require multi-camera corroboration, neutral fill. No reserve
or invented text; actual distant source may only resolve coarse color variation."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-vendor-fixtures-1954';G=json.load(open(O/'yellow-cabinet-fit-public.json'));M=json.load(open(O/'yellow-cabinet-training-color-public.json'));R=json.load(open(O/'yellow-cabinet-render-public.json'));D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));t=np.array([.5707710618,.8211092467]);n=np.array([-.8211092467,.5707710618])
f=np.array([-.27,.025,-.962]);f/=np.linalg.norm(f);r=np.cross(f,[0,1.,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
W,H=72,112;X,Y=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H);rows=[56,59,62,65,68];res={}
surfaces={}
for p in R['placements']:
 k=p['key'];C=np.array(p['centerXZ']);Y0=p['groundY']+(.72 if k=='tallYellow'else .46);Y1=p['groundY']+p['heightM']-.04;ww=p['widthM']-.09;ll=p['lengthM']-.09
 for name in ['rear','inland']:
  if name=='rear':XZ=C+t*(p['lengthM']/2-.010)+ww*(.5-X[...,None])*n
  else:XZ=C+n*(p['widthM']/2-.012)+ll*(.5-X[...,None])*t
  xyz=np.stack([XZ[...,0],Y1-.032-(Y1-Y0-.064)*Y,XZ[...,1]],-1)
  surfaces[(k,name)]=xyz
A={k:[] for k in surfaces};V={k:[] for k in surfaces}
for i in rows:
 im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2]
 for (k,name),xyz in surfaces.items():
  p=G['input'][k][str(i)];top,bt=np.array(p);v=xyz-D['C'][i];z=v@f;px=419.5+432*(v@r)/z;py=299.5-432*(v@u)/z;vr=v/np.linalg.norm(v,axis=-1)[...,None];loc=vr@D['R'][i];theta=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1));sx=theta/(2*np.pi)*ww-.5;sy=(.5-el/np.pi)*hh-.5;val=np.stack([map_coordinates(im[:,:,z],(sy,sx),order=1,mode='wrap')for z in range(3)],-1)/255
  # Restrict to a conservative projected warm display family and approximate source panel support.
  pxw=max(5.,(bt[1]-top[1])*.55)
  good=(z>0)&(abs(px-top[0])<pxw)&(py>top[1]-2)&(py<bt[1]-1)&(val[...,0]>.43)&(val[...,1]>.32)&(val[...,2]<val[...,0]*1.02)&(val[...,0]+val[...,1]-2*val[...,2]>.08)
  A[k,name].append(val);V[k,name].append(good)
for (k,name) in surfaces:
 a=np.array(A[k,name]);v=np.array(V[k,name]);med=np.nanmedian(np.where(v[...,None],a,np.nan),axis=0)
 err=np.nanmean(abs(a-med[None]),axis=-1);good=v&(err<.16);count=good.sum(0);med=np.nanmedian(np.where(good[...,None],a,np.nan),axis=0);ok=(count>=2)&np.isfinite(med).all(-1)
 color=np.array(M['cabinets'][k]['medianEncodedRGB']);fill=np.broadcast_to(color,med.shape).copy();fill[ok]=med[ok]
 # Gentle smoothing avoids sharp artificial edges at inferred texture gaps.
 fill=np.clip(gaussian_filter(fill,(.55,.55,0)),0,1);namefile=f'{k}-{name}-display-private.png';Image.fromarray(np.uint8(fill*255+.5)).save(O/namefile);Image.fromarray(np.uint8(ok)*255).save(O/f'{k}-{name}-display-support-private.png')
 res[k+'-'+name]={'supportFrac':float(ok.mean()),'agree2Pixels':int(ok.sum()),'pixels':int(ok.size),'medianSourceRGB':np.median(med[ok],axis=0).tolist()if ok.any()else color.tolist(),'sourceRows':rows}
rep={'limits':'Source-native photo variation on fixed estimated display planes, at least two agreeing observations; no claim of legible signage, fill uses actual source median and lowpass. Source reserve excluded. These are appearance estimates only.','surfaces':res}
(O/'yellow-cabinet-display-bake-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))

"""Bake the visible front and side of a constrained distant tower from actual calibrated
training panoramas. Native equirectangular sampling, source silhouette and color gating,
multi-view agreement; no reserve image colors. Inferred fills tracked separately."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates,distance_transform_edt,gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-construction-1951';G=json.load(open(O/'construction-tower-volume-public.json'));D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'))
G0=json.load(open(O/'construction-tower-fit-public.json'));rows=G0['observations'];outer=G['additionalOuterRightAndLowerY']
f=np.array([-.27,.025,-.962]);f/=np.linalg.norm(f);r=np.cross(f,[0,1.,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
L=np.array(G['frontLeftXYZ']);R=np.array(G['frontRightXYZ']);B=np.array(G['farRightXYZ']);top=L[1];low=G['lowerVisibleY'];W,H=96,360
X,Y=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H)
def world(a,b):
 P=a+(b-a)*X[...,None];P[...,1]=top-(top-low)*Y;return P
surfaces={'front':world(L,R),'side':world(R,B)}
samples={k:[] for k in surfaces};valid={k:[] for k in surfaces}
for i in G['trainRows']:
 # Distinct original native panorama, no held-out photo.
 image=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg").convert('RGB'));hh,ww=image.shape[:2]
 pick=rows[str(i)];ext=outer[str(i)]
 for name,P in surfaces.items():
  v=P-D['C'][i];z=v@f;xx=419.5+432*(v@r)/z;yy=299.5-432*(v@u)/z;vr=v/np.linalg.norm(v,axis=-1)[...,None];loc=vr@D['R'][i]
  theta=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1));sx=theta/(2*np.pi)*ww-.5;sy=(.5-el/np.pi)*hh-.5
  a=np.stack([map_coordinates(image[:,:,k],(sy,sx),order=1,mode='wrap') for k in range(3)],-1)/255.0
  # Broad hand-picked training silhouette, margin avoids invalid sky across edge.
  roof=min(pick[0][1],pick[1][1],ext[1]);left=pick[0][0]-.4;right=ext[0]+.35
  good=(yy>=roof+.65)&(yy<=ext[2]-1.)&(xx>=left+.4)&(xx<=right-.3)&(z>0)
  # Reject pastel sky leaks and very bright neighboring objects.
  good&=(a[...,0]-a[...,2]<.115)&(a.mean(-1)<.80)&(a.mean(-1)>.12)
  samples[name].append(a);valid[name].append(good)
frontPalette=None;report={'limits':'Actual native panorama texture samples projected onto the fixed visible front/side fit, with source-derived silhouette and sky gating. Per-texel median, at least three agreeing cameras. Unsupported front texels nearest-filled; unsupported side filled by same-height front material to avoid pastel sky bleeding, inferred rather than evidence. Resolution oversamples distant source; no invented fine detail. Not a lighting measurement.','trainRows':G['trainRows'],'surfaces':{}}
for name in surfaces:
 A=np.array(samples[name]);V=np.array(valid[name]);masked=np.where(V[...,None],A,np.nan)
 with np.errstate(invalid='ignore'):
  M=np.nanmedian(masked,axis=0)
 delta=np.nanmean(abs(masked-M[None]),axis=-1);good=V&(delta<.10);count=good.sum(0);M=np.nanmedian(np.where(good[...,None],A,np.nan),axis=0)
 ok=(count>=3)&np.isfinite(M).all(-1)
 if name=='front':
  frontPalette=np.nanmedian(np.where(ok[...,None],M,np.nan),axis=1)
  frontPalette=np.where(np.isfinite(frontPalette),frontPalette,np.nanmedian(M[ok],axis=0))
 else:
  # The pale sky bleeds into the oblique edge in multiple views. Require
  # consistent cool cladding family relative to the independently baked front.
  pal=frontPalette[:,None,:];ch=(M[...,0]-M[...,2])-(pal[...,0]-pal[...,2])
  ok&=(ch<.045)&(np.max(abs(M-pal),axis=-1)<.14)
 print(name,'agree3',ok.sum(),'of',ok.size,flush=True);assert ok.sum()>ok.size*.33, f'Insufficient {name} support'
 ids=distance_transform_edt(~ok,return_distances=False,return_indices=True);fill=M[ids[0],ids[1]];fill[ok]=M[ok]
 if name=='side':
  # Fill unsupported side from same-height front material, not adjacent sky.
  # Tint is deliberately mild and inferred. Keep supported side texture only.
  fill[~ok]=np.broadcast_to(frontPalette[:,None,:]*[.94,.96,.98],fill.shape)[~ok]
 Image.fromarray(np.uint8(np.clip(fill*255+.5,0,255))).save(O/f'construction-{name}-atlas-private.png')
 Image.fromarray(np.uint8(ok)*255).save(O/f'construction-{name}-support-private.png')
 report['surfaces'][name]={'textureSize':[W,H],'multiCameraPixels':int(ok.sum()),'totalPixels':int(ok.size),'supportedFraction':float(ok.mean()),'medianRGB':np.median(M[ok],axis=0).tolist(),'medianCameraCount':float(np.median(count[ok])),'inferredFillPixels':int((~ok).sum())}
(O/'construction-face-bake-public.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

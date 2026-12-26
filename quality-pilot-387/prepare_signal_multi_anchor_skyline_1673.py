"""Native calibrated dusk skyline texture and conservative source-city alpha.
No reference photo is placed as a panorama in the scene: later shader
projects this only onto existing 3D mapped surfaces with actual-depth gate.
Additional selected anchors 60 and 73; source62/70 remain candidate reserve.
"""
import numpy as np,json,sys
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,binary_closing,binary_opening,binary_fill_holes,label,gaussian_filter,distance_transform_edt
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';O=J/'signal-multi-anchor-skyline-1673';O.mkdir(exist_ok=True)
A=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=A['C'];R=A['R'];cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));files={f.stem:f for d in ('original-panoramas-1497','original-panoramas-1504')for f in(J/d).glob('*.jpg')}
cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));delta=np.array(cfg['targetXYZ'])-np.array(cfg['actualWalkingHeightCameraXYZ'])
W,H,F=1800,1200,1200;f=delta/np.linalg.norm(delta);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
i=int(sys.argv[1]);xx,yy=np.meshgrid(np.arange(W)+.5-W/2,H/2-(np.arange(H)+.5));ray=f+xx[:,:,None]/F*r+yy[:,:,None]/F*u;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);loc=ray@R[i]
im=np.asarray(Image.open(files[cam[i]['id']]).convert('RGB'));hh,ww=im.shape[:2];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(loc[...,1]);mx=th/(2*np.pi)*ww-.5;my=np.clip((.5-el/np.pi)*hh-.5,0,hh-1)
src=np.stack([map_coordinates(im[:,:,j],(my,mx),order=1,mode='wrap')for j in range(3)],axis=-1).astype(np.uint8)
# Manually predeclared calibrated open-sky patches: left of Pearl Tower
# and between prominent tower silhouettes. Fit robust rowwise radiance
# through these source-only samples. No validation crops used.
patches=[(0,0,300,450),(0,450,118,545),(470,0,1050,350),(1090,0,1310,250),(1450,0,1800,420),(1480,420,1800,485),(562,380,650,535),(390,150,680,345),(72,512,98,555),
 (0,480,80,580),(0,580,44,618),(510,470,558,580),(538,588,558,644),(940,462,952,616),(1058,455,1082,595),(1478,420,1518,472),(1620,460,1638,560),(1765,460,1799,595),(226,470,260,542),(320,460,342,660)]
# Distributed 2D sky samples include lower inter-building gaps; robust
# fit in horizontal bands using smooth low-order polynomial terms.
pts=[];aa=[]
for x0,y0,x1,y1 in patches:
 for y in range(y0,y1,4):
  for x in range(x0,x1,8):
   a=src[max(0,y-1):y+2,max(0,x-1):x+2];pts.append([x,y]);aa.append(np.median(a.reshape(-1,3),0))
pts=np.array(pts,dtype=float);aa=np.array(aa)
def design(x,y):
 x=(np.asarray(x)-900)/900;y=np.asarray(y)/700
 return np.stack([np.ones_like(x),x,y,x*x,x*y,y*y,x*y*y,y*y*y,y*y*y*y],-1)
D=design(pts[:,0],pts[:,1]);good=np.ones(len(pts),bool)
for k in range(6):
 B=np.linalg.lstsq(D[good],aa[good],rcond=None)[0];err=np.linalg.norm(D@B-aa,axis=1);good=err<max(11.,np.percentile(err,83))
X,Y=np.meshgrid(np.arange(W),np.arange(H));sky=np.clip(design(X,Y)@B,0,255)
diff=np.linalg.norm(src.astype(float)-sky,axis=2)
# City foreground cannot include the original source water. Buildings
# terminate around y=350 on the 900x600 calibrated image.
r0,g0,b0=src.astype(float).transpose(2,0,1);warm_sky=(Y>470)&(Y<666)&(r0>205)&(r0-g0>9)&(r0-g0<60)&(g0-b0>=-10)&(g0-b0<36)&(diff<36)
raw=(diff>23)&(~warm_sky);raw[702:]=False;raw[:16]=False
raw=binary_closing(raw,structure=np.ones((3,3)));raw=binary_opening(raw,structure=np.ones((2,2)))
# Keep only sizeable components associated with the lower skyline or
# with legitimate prominent upper structures, not compression specks.
labs,ns=label(raw);count=np.bincount(labs.ravel());allow=count>75;allow[0]=False;mask=allow[labs];mask=binary_fill_holes(mask);mask[702:]=False
# conservative soft edge interior. No source sky pixels are used by
# physical surfaces. Shape outside mapped depth is not synthesized.
dist=distance_transform_edt(mask);alpha=np.clip((dist-.8)/2.5,0,1)
rgba=np.dstack([src,np.uint8(alpha*255+.5)]);Image.fromarray(rgba).save(O/f'source{i}-skyline-alpha-private.png')
# Output an explanatory visualization, not a rendered result.
proof=src.copy();proof[~mask]=np.uint8(proof[~mask]*.25);Image.fromarray(proof).resize((900,600)).save(O/f'source{i}-mask-diagnostic-private.jpg',quality=93)
rep={'fitCamera':i,'sourceCropWidth':W,'sourceCropHeight':H,'sourceMaskPixels':int(mask.sum()),'nonzeroAlphaPixels':int((alpha>0).sum()),'skyFitSamples':int(good.sum()),'medianSkyFitRGBError':float(np.median(err[good])),'limits':'Skyline mask from existing source RGB and conservative color divergence. Inferred mask, not exact semantic labels. No source water or painted sky used for a skyline projection. Source62/70 are candidate-reserve, not prior whole-photo holdouts.'}
(O/f'source{i}-mask-public.json').write_text(json.dumps(rep,indent=2));print(rep)

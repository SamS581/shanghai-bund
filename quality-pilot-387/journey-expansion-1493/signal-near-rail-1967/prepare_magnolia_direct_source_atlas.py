"""Training-only observed upper dusk appearance on exact existing native
Magnolia faces 10/11. Actual source silhouette-based UV rectification only;
no geometry, pose, light, albedo or emissive power inference. Corroborated
source color with strict eroded silhouette, no unsupported pixel filling."""
import json,numpy as np,hashlib
from pathlib import Path
from PIL import Image
from scipy.spatial import ConvexHull
from scipy.ndimage import map_coordinates,binary_opening
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);D=json.load((P/'magnolia-native-exact-mesh-material-private.json').open());V=np.array(D['vertices']);C={q['row']:q for q in json.load((P/'magnolia-train-cameras-private.json').open())};M=json.load((P/'magnolia-manual-train-marks-private.json').open());G=json.load((P/'magnolia-manual-train-grid-private.json').open());W,H=120,768;U,T=np.meshgrid((np.arange(W)+.5)/W,1-(np.arange(H)+.5)/H)
def proj(q,c):
 a=(q-B@np.array(c['cameraLocalM']))@np.asarray(c['nativeFrame']).T;return np.array(c['principal'])+c['focal']*a[...,:2]/a[...,2:]
def bounds(poly,y):
 xs=[]
 for p,q in zip(poly,np.roll(poly,-1,axis=0)):
  if min(p[1],q[1])<=y<=max(p[1],q[1])and abs(p[1]-q[1])>1e-8:xs.append(p[0]+(y-p[1])*(q[0]-p[0])/(q[1]-p[1]))
 return min(xs),max(xs)
def observed(face,c,mark,grid,role):
 pts=V[D['faces'][face]['vertices']];world=(pts[0]*(1-U)[...,None]+pts[1]*U[...,None])*(1-T)[...,None]+(pts[3]*(1-U)[...,None]+pts[2]*U[...,None])*T[...,None];normal=np.asarray(D['faces'][face]['normal']);O=B@np.array(c['cameraLocalM']);inc=((O-world)*normal).sum(-1)/np.linalg.norm(O-world,axis=-1);uv=proj(world,c);poly=proj(V,c);poly=poly[ConvexHull(poly).vertices];r=sorted([(next(q['y']for q in grid['scanlines']if q['z']==int(z)),ab)for z,ab in mark.items()]);ys=np.array([a[0]for a in r]);src=np.array([a[1]for a in r]);native=np.array([bounds(poly,y)for y in ys]);yy=uv[...,1];nl=np.interp(yy,ys,native[:,0]);nr=np.interp(yy,ys,native[:,1]);sl=np.interp(yy,ys,src[:,0]);sr=np.interp(yy,ys,src[:,1]);x=sl+(uv[...,0]-nl)/(nr-nl)*(sr-sl);ok=(world[...,2]>=180)&(world[...,2]<=310)&(yy>=ys[0])&(yy<=ys[-1])&(x>=sl+3)&(x<=sr-3)&(inc>.85);im=np.asarray(Image.open(P/f'magnolia-{c["row"]}-{role}-private.jpg').convert('RGB'))/255.;rgb=np.stack([map_coordinates(im[...,k],[yy,x],order=1,mode='nearest')for k in range(3)],-1);return rgb,ok
# Expose helper for independent held evaluation, no actual held accessed here.
def prior_texture(face):
 rec=D['faces'][face];n='2004 Magnolia visible photo facade UV';a=np.asarray(rec['uv'][n]);uv=(a[0]*(1-U)[...,None]+a[1]*U[...,None])*(1-T)[...,None]+(a[3]*(1-U)[...,None]+a[2]*U[...,None])*T[...,None];im=np.asarray(Image.open(P/'magnolia-native-export-magnolia-visible-facade-native-private.png').convert('RGB'))/255.;h,w=im.shape[:2];old=np.stack([map_coordinates(im[...,k],[(1-uv[...,1])*(h-1),uv[...,0]*(w-1)],order=1,mode='nearest')for k in range(3)],-1);a=np.asarray(Image.open(P/f'magnolia-native-export-original-corridor-third-magnolia-face{face}-atlas-private.jpg').convert('RGB'))/255.;mask=np.asarray(Image.open(P/f'magnolia-native-export-original-corridor-third-magnolia-face{face}-mask-private.png').convert('L'))/255.*.86;return old*(1-mask[...,None])+a*mask[...,None]
if __name__=='__main__':
 out=[]
 for face in (10,11):
  cols=[];valid=[]
  for r,mark in M.items():
   c=C[int(r)];assert c['role']=='train';rgb,ok=observed(face,c,mark,G[r],'train');cols.append(rgb);valid.append(ok)
  A=np.asarray(cols);K=np.asarray(valid);masked=np.where(K[...,None],A,np.nan);import warnings
  with warnings.catch_warnings():
   warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(masked,axis=0)
  agree=K&(np.mean(abs(A-med[None,...]),axis=-1)<=.095);count=agree.sum(0);strict=binary_opening(count>=3,structure=np.ones((3,3)));sumc=np.sum(np.where(agree[...,None],A,0),axis=0);color=sumc/np.maximum(count[...,None],1);rgba=np.zeros((H,W,4),dtype=np.uint8);rgba[...,:3]=np.round(np.clip(color,0,1)*255).astype(np.uint8);rgba[...,3]=strict.astype(np.uint8)*255;name=f'magnolia-direct-observed-dusk-face{face}-private.png';Image.fromarray(rgba).save(P/name);old=prior_texture(face);oldMed=np.median(old[strict],axis=0).tolist();newMed=np.median(color[strict],axis=0).tolist();rec=dict(face=face,strictTexels=int(strict.sum()),medianAgreeingCameras=float(np.median(count[strict]))if strict.any()else 0,oldRawAtlasMedianRGB=oldMed,newObservedMedianRGB=newMed,sha256=hashlib.sha256((P/name).read_bytes()).hexdigest());out.append(rec);print(rec,flush=True)
 report=dict(faces=out,gate=dict(heldRows=[40,61,79,99,114,126],minStrictTexelsPerFace=5000,minHeldRowsPerFace=4,minHeldTexelsPerFaceRow=1000,minImprovedRowsPerFace=4,minRelativeHeldRawColorImprovement=.15,maxPerHeldRelativeRegression=.03),limits='Direct uncalibrated observed source image appearance, not physical albedo/radiance/power. Source silhouette UV rectification only, no actual camera/mesh change. Native actual source texture compare and actual raw render required. No generated missing texture.')
 (P/'magnolia-direct-observed-dusk-frozen-private.json').write_text(json.dumps(report,indent=2));print(hashlib.sha256((P/'magnolia-direct-observed-dusk-frozen-private.json').read_bytes()).hexdigest())

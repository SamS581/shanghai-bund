"""Calibrated, coherent parametric landmark with original training-photo colors.

Tower centers/heights come from CP311 photo triangulation. Radii/profile are
explicit geometric approximations; back-facing/unobserved colors are mirrored
within components and labeled inferred. No holdout data used by the bake.
"""
import argparse,ctypes,json,struct
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
cv2.setNumThreads(1)
p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('originals',type=Path);p.add_argument('calibration',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
m=json.load(open(a.calibration));AX,AZ=m['axisXZ'];_,lo,hi,sm,tip=m['heightKnotsNew'];P=[];N=[];F=[];G=[]
def loft(profile,sides,component,xoff=0.,zoff=0.):
 start=len(P);rings=np.asarray(profile,float);dh=np.gradient(rings[:,0]);dr=np.gradient(rings[:,1])
 for j,((y,rad),dy,dd) in enumerate(zip(rings,dh,dr)):
  for k in range(sides):
   th=k*2*np.pi/sides;P.append([AX+xoff+rad*np.cos(th),y,AZ+zoff+rad*np.sin(th)]);nn=np.array([dy*np.cos(th),-dd,dy*np.sin(th)]);N.append(nn/max(np.linalg.norm(nn),1e-6));G.append(component)
  if j:
   b=start+(j-1)*sides;c=start+j*sides
   for k in range(sides):
    l=(k+1)%sides;F.extend([[b+k,b+l,c+k],[b+l,c+l,c+k]])
def sphere(y,r,comp):
 t=np.linspace(-np.pi/2,np.pi/2,max(40,int(np.pi*r/.85)));loft(np.stack([y+r*np.sin(t),np.maximum(.02,r*np.cos(t))],-1),96,comp)
def shaft(y0,y1,r0,r1,comp,xoff=0.,zoff=0.):
 y=np.linspace(y0,y1,max(3,int((y1-y0)/.9)+1));r=np.linspace(r0,r1,len(y));loft(np.stack([y,r],-1),64,comp,xoff,zoff)
# Do not guess the cluttered lower 70m building/leg complex. Leave it to the
# existing scene. Shape is fully spherical/axial above the measured sphere.
sphere(lo,24.0,0)
# Photo-visible lattice, not a solid core: two approximate pillars and
# eight actual visible horizontal openings. Back/hidden members inferred.
sep=6.1;theta=.28;dx=sep*np.sin(theta);dz=sep*np.cos(theta);yb=lo+17;yt=hi-15
shaft(yb,yt,3.6,3.5,1,-dx,-dz);shaft(yb,yt,3.6,3.5,1,dx,dz)
for h in np.linspace(yb+5,yt-5,9):shaft(h-1.7,h+1.7,8.8,8.8,7)
sphere(hi,21.6,2)
shaft(hi+18,sm-4,5.6,4.0,3);sphere(sm,6.5,4)
shaft(sm+5,tip-38,2.7,1.5,5);shaft(tip-38,tip,1.25,.35,6)
P=np.asarray(P,'f4');N=np.asarray(N,'f4');F=np.ascontiguousarray(F,'u4');G=np.array(G,'i2');V=len(P)
lib=ctypes.CDLL('/tmp/raster_landmark_312.so');lib.render_color.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
poses=json.load(open(a.capture/'poses.json'))['poses'];train=sorted([q for q in poses if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);holdout=sorted([q for q in poses if q['role']=='holdout'],key=lambda q:q['cameraLocalM'][2]);chosen=[train[k] for k in np.linspace(0,len(train)-1,24).astype(int)]
def project(q,W,H,pts=P):
 C=np.array(q['cameraLocalM'],dtype='f4');Q=np.array(q['rotationCameraToWorld'],dtype='f4');v=(pts-C)@Q;d=np.linalg.norm(v,axis=1);u=(np.arctan2(v[:,0],-v[:,2])%(2*np.pi))*W/(2*np.pi)-.5;y=(.5-np.arcsin(np.clip(v[:,1]/d,-1,1))/np.pi)*H-.5;cx=np.median(u);u=(u-cx+W/2)%W-W/2+cx
 return np.stack([u,y,d],-1).astype('f4'),C
def raster(proj,rgb):
 x0=int(np.floor(proj[:,0].min()))-4;y0=int(np.floor(proj[:,1].min()))-4
 w=int(np.ceil(proj[:,0].max()))-x0+5;h=int(np.ceil(proj[:,1].max()))-y0+5
 pr=proj.copy();pr[:,:2]-=[x0,y0];pr=np.ascontiguousarray(pr,'f4');z=np.full((h,w),np.inf,'f4');col=np.zeros((h,w,3),'f4')
 lib.render_color(pr.ctypes.data,np.ascontiguousarray(rgb,'f4').ctypes.data,F.ctypes.data,len(F),w,h,z.ctypes.data,col.ctypes.data)
 return x0,y0,z,col
colors=[];weights=[]
for q in chosen:
 assert q['role']=='train'
 with Image.open(a.originals/(q['id']+'.jpg')) as im:
  W,H=im.size;proj,C=project(q,W,H);x0,y0,z,_=raster(proj,np.ones_like(P));h,w=z.shape
  # The source is equirectangular, and the narrow tower can cross the wrap.
  xx=np.arange(x0,x0+w)%W
  if (xx[1:]>=xx[:-1]).all():I=np.asarray(im.crop((int(xx[0]),y0,int(xx[-1])+1,y0+h)).convert('RGB'))
  else:I=np.asarray(im.convert('RGB'))[y0:y0+h][:,xx]
 u=proj[:,0]-x0;v=proj[:,1]-y0
 idx=np.clip(np.rint(u).astype(int),0,w-1);idy=np.clip(np.rint(v).astype(int),0,h-1)
 # Only front-side vertices agreeing with the rendered physical surface.
 # Semantic sky is negative evidence only after 3px erosion.
 dist=proj[:,2];view=(C-P)/dist[:,None];front=np.sum(view*N,axis=1)
 own=z[idy,idx];own=np.where(np.isfinite(own),own,dist)
 visible=(front>.12)&(abs(own-dist)<7)
 lab=np.asarray(Image.open(a.capture/'train'/(q['id']+'-labels.png')));lh,lw=lab.shape
 U=np.rint((proj[:,0]+.5)*lw/W-.5).astype(int)%lw;Y=np.clip(np.rint((proj[:,1]+.5)*lh/H-.5).astype(int),0,lh-1)
 sky=cv2.erode(np.uint8(lab==10),np.ones((3,3),np.uint8));visible&=sky[Y,U]==0
 # No visible foreground object can supply tower surface color.
 visible&=~np.isin(lab[Y,U],[11,12,13,14,15,16,17,18])
 # Exclude source silhouettes by front-facing weight; bilinear samples.
 col=np.concatenate([cv2.remap(I.astype('f4')/255,u[k:k+16000].reshape(-1,1).astype('f4'),v[k:k+16000].reshape(-1,1).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,3) for k in range(0,V,16000)])
 colors.append(col);weights.append(np.where(visible,front**2,0));print(q['id'],int(visible.sum()),flush=True)
C=np.stack(colors);W=np.stack(weights);count=(W>0).sum(0);obs=count>=3
# Robust photometric blend. Use weighted mean, reject deviations from it,
# then retain agreement from the nearest contributing views. Source color
# varies over dusk capture; this produces a shared material, not view sprites.
mean=(C*W[...,None]).sum(0)/np.maximum(W.sum(0)[:,None],1e-6);dev=np.abs(C-mean).mean(-1)
rw=W*np.exp(-(dev/.14)**2);rgb=(C*rw[...,None]).sum(0)/np.maximum(rw.sum(0)[:,None],1e-6)
# Preserve unobserved geometry but explicitly label its color as inferred.
# Mirror around west-facing half; then nearest observed same-component
# vertex with stronger vertical weighting. No outside photographs.
for g in np.unique(G):
 known=(G==g)&obs;miss=(G==g)&~obs
 if not known.any():rgb[miss]=[.45,.43,.44];continue
 PP=P.copy();PP[:,0]=AX-np.abs(PP[:,0]-AX);PP[:,1]*=4
 ids=np.flatnonzero(known);near=cKDTree(PP[ids]).query(PP[miss])[1];rgb[miss]=rgb[ids[near]]
rgb=np.clip(rgb,0,1).astype('f4')
np.savez_compressed(a.out/'pearl-model.npz',vertices=P,triangles=F,rgb=rgb,sourceCounts=count,observed=obs,component=G)
with open(a.out/'pearl-dusk-313.bin','wb') as f:f.write(struct.pack('<II',V,F.size));f.write(P.astype('<f4').tobytes());f.write(rgb.astype('<f4').tobytes());f.write(F.astype('<u4').tobytes())
# Holdouts enter only now: standalone mesh on flat dark gray (not a
# deceptive composite with the original scene). Color error on visible
# surface interior + training-independent whole-photo checks.
grid=Image.new('RGB',(1000,710),'#252525');d=ImageDraw.Draw(grid);results=[]
for j,i in enumerate([3,12,23]):
 q=holdout[i];assert q['role']=='holdout'
 with Image.open(a.originals/(q['id']+'.jpg')) as im:
  w0,h0=im.size;pr,C0=project(q,w0,h0);x0,y0,z,render=raster(pr,rgb);h,w=z.shape;xx=np.arange(x0,x0+w)%w0
  I=np.asarray(im.convert('RGB'))[y0:y0+h][:,xx]
 mask=np.isfinite(z);eroded=cv2.erode(np.uint8(mask),np.ones((3,3),np.uint8))>0
 ref=I.astype('f4')/255;mae=float(np.abs(ref[eroded]-render[eroded]).mean())
 vis=Image.fromarray(np.uint8(np.where(mask[...,None],render,.21)*255))
 real=Image.fromarray(I)
 # Wider crops placed side by side at fixed scale in diagnostic.
 for k,(im,title) in enumerate([(real,'Withheld photograph'),(vis,'Coherent textured 3D mesh')]):
  im=im.resize((min(148,im.width),round(im.height*min(148,im.width)/im.width)),Image.Resampling.LANCZOS);im.thumbnail((155,645))
  x=j*333+k*166+(166-im.width)//2;y=40
  grid.paste(im,(x,y));d.text((j*333+k*166+3,13),title,fill='white')
 d.text((j*333+8,675),f'Interior RGB MAE: {mae:.3f} | {int(eroded.sum())} px',fill='white')
 results.append({'holdoutOrdinal':i,'renderPixels':int(mask.sum()),'interiorPixels':int(eroded.sum()),'interiorRGBMAE':mae})
grid.save(a.out/'heldout-mesh-comparison.jpg',quality=93)
report={'vertices':V,'triangles':len(F),'trainingViews':len(chosen),'observedColorVertices':int(obs.sum()),'inferredColorVertices':int((~obs).sum()),'holdouts':results,'limits':'Training-only original photo color, manually triangulated center heights, estimated radii and two-column lattice with inferred connections, inferred unseen back colors, no lower building/leg complex. Isolated CPU diagnostics, not yet integrated browser.'}
(a.out/'report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)

"""Estimate relative-to-metric ground scale and compare neural depth with COLMAP."""
import json,sys
from pathlib import Path
import numpy as np, pycolmap as c
from scipy.spatial.transform import Rotation
root=Path(sys.argv[1]);model=Path(sys.argv[2]);npz=Path(sys.argv[3]);r=c.Reconstruction(str(model))
a=sorted([im for im in r.images.values() if im.has_pose],key=lambda im:im.name)
C=np.array([im.projection_center() for im in a]);up=np.mean([-im.cam_from_world().rotation.matrix()[1] for im in a],axis=0);up/=np.linalg.norm(up)
P=np.array([p.xyz for p in r.points3D.values()]);colors=np.array([p.color for p in r.points3D.values()]);ids=list(r.points3D.keys())
ground=[]
for id,p in r.points3D.items():
 hits=0
 for obs in p.track.elements:
  im=r.images[obs.image_id];xy=im.points2D[obs.point2D_idx].xy
  # Lower-left or lower-right image sections, avoiding centrally overlaid text.
  if int(Path(im.name).stem)>=25 and 455<xy[1]<633 and (xy[0]<450 or xy[0]>1000):hits+=1
 if hits>=2:ground.append(p.xyz)
ground=np.array(ground);print('ground candidates',len(ground),'up',up,flush=True)
rng=np.random.default_rng(2026);best=None
for _ in range(4000):
 q=ground[rng.choice(len(ground),3,replace=False)];n=np.cross(q[1]-q[0],q[2]-q[0]);norm=np.linalg.norm(n)
 if norm<1e-8:continue
 n/=norm
 if n@up<0:n=-n
 if n@up<.92:continue
 d=-n@q[0];distance=C@n+d
 if np.median(distance)<.1 or np.median(distance)>4:continue
 e=abs(ground@n+d);num=int((e<.035).sum())
 if best is None or num>best[0]:best=(num,n,d)
if best is None:raise RuntimeError('No ground plane')
num,n,d=best;good=abs(ground@n+d)<.035
q=ground[good];u,s,v=np.linalg.svd(q-q.mean(0),full_matrices=False);n=v[-1]
if n@up<0:n=-n
d=-q.mean(0)@n
height=C@n+d;scale=1.68/np.median(height);print('ground',num,len(ground),'height raw range',np.percentile(height,[0,25,50,75,100]),'scale',scale,'normal',n,flush=True)
fwd=C[-1]-C[8];fwd-=n*(fwd@n);fwd/=np.linalg.norm(fwd);right=np.cross(n,fwd);right/=np.linalg.norm(right)
origin=C[8]-n*height[8]
R=np.stack([right,n,fwd],axis=0)
world=lambda p:(p-origin)@R.T*scale
Cworld=world(C);Pworld=world(P)
print('relative path',Cworld[0],Cworld[-1],np.linalg.norm(Cworld[-1]-Cworld[0]),flush=True)
# Fit DA3 cameras against COLMAP orientation and train centers.
D=np.load(npz);ED=D['extrinsics'][0];KD=D['intrinsics'][0];Dc=-np.einsum('nij,nj->ni',ED[:,:,:3].transpose(0,2,1),ED[:,:,3])
lookup={im.name:im for im in a};names=[Path(x).name for x in D['paths']];Ci=np.array([lookup[x].projection_center() for x in names]);Rc=np.array([lookup[x].cam_from_world().rotation.matrix() for x in names]);rot=np.array([r.T@e[:,:3] for r,e in zip(Rc,ED)])
u,s,v=np.linalg.svd(rot[:7].mean(0));A=u@v
if np.linalg.det(A)<0:u[:,-1]*=-1;A=u@v
X=Dc@A.T;X0=X[:7]-X[:7].mean(0);Y0=Ci[:7]-Ci[:7].mean(0);sc=(X0*Y0).sum()/(X0*X0).sum();t=Ci[:7].mean(0)-sc*X[:7].mean(0)
pred=X*sc+t;err=np.linalg.norm(pred-Ci,axis=1)*scale
print('DA3 trajectory (metric approximate)',sc,t,'errors',err,'heldout median',np.median(err[7:]),flush=True)
# Sample predicted depth against the COLMAP points observed in each same frame.
stats=[]
for i,name in enumerate(names):
 im=lookup[name];camera=r.cameras[im.camera_id];xy=[];actual=[]
 for pt in im.points2D:
  if not pt.has_point3D():continue
  point=r.points3D[pt.point3D_id]
  dep=im.cam_from_world()*point.xyz
  if dep[2]<=0:continue
  x0,y0,w,h,*_=D['boxes'][i];u=int(round(x0+pt.xy[0]/1280*w));v=int(round(y0+pt.xy[1]/720*h))
  if 0<=u<504 and 0<=v<504:xy.append((v,u));actual.append(dep[2]*scale)
 xy=np.array(xy);actual=np.array(actual);est=D['depth'][0,i,xy[:,0],xy[:,1]]*sc*scale;conf=D['depth_conf'][0,i,xy[:,0],xy[:,1]];sel=(conf>1.2)&(est>0)&(actual<45)
 e=abs(est[sel]-actual[sel]);stats.append({'name':name,'n':int(sel.sum()),'median_m':float(np.median(e)) if len(e) else None,'median_relative':float(np.median(e/actual[sel])) if len(e) else None});print(stats[-1],flush=True)
out={'points':len(P),'registered':len(a),'reprojection_px':r.compute_mean_reprojection_error(),'ground_candidates':len(ground),'ground_inliers':int(good.sum()),'ground_assumed_camera_height_m':1.68,'scale':float(scale),'origin':origin.tolist(),'R':R.tolist(),'camera_path_m':Cworld.tolist(),'camera_names':[im.name for im in a],'path_length_m':float(np.linalg.norm(np.diff(Cworld,axis=0),axis=1).sum()),'da3_rotation':A.tolist(),'da3_scale':float(sc),'da3_translation':t.tolist(),'da3_camera_errors_m':err.tolist(),'same_source_depth_consistency':stats}
(root/'alignment.json').write_text(json.dumps(out,indent=2))
np.savez_compressed(root/'relative-cloud.npz',p=Pworld,c=colors,camera=Cworld)

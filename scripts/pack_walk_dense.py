"""Pack metric-approximate video stereo surfaces, conservatively mapped
using the observed central Customs gate and OSM front wall."""
import sys,json,base64,gzip, numpy as np,pycolmap as c
from pathlib import Path
from scipy.ndimage import distance_transform_edt,median_filter,gaussian_filter
from PIL import Image
root=Path(sys.argv[1]);model=c.Reconstruction(sys.argv[2]);align=json.load(open(root/'alignment.json'));stats=json.load(open(root/'dense-results.json'))
G=np.array(align['R']);origin=np.array(align['origin']);scale=align['scale']
im=next(im for im in model.images.values() if im.name=='017.jpg')
P=[]
for p in im.points2D:
 if p.has_point3D() and .38*1280<p.xy[0]<.65*1280 and .22*720<p.xy[1]<.89*720:P.append((model.points3D[p.point3D_id].xyz-origin)@G.T*scale)
P=np.array(P);rng=np.random.default_rng(2026);best=None
for _ in range(1000):
 a,b=P[rng.choice(len(P),2,replace=False)][:,[0,2]]
 if abs(a[1]-b[1])<.2:continue
 m=(a[0]-b[0])/(a[1]-b[1]);q=a[0]-m*a[1]
 if abs(m)>.6:continue
 e=abs(P[:,0]-m*P[:,2]-q);n=int((e<.15).sum())
 if best is None or n>best[0]:best=n,m,q
n,m,q=best;good=abs(P[:,0]-m*P[:,2]-q)<.15;anchor=np.median(P[good],axis=0)
# Approximate visible gate center on the mapped front-wall line. Y stays in
# the estimated ground frame; only horizontal yaw and translation are fitted.
target=np.array([-54.0,119.2]);theta=np.arctan(.115)-np.arctan(m);rot=np.array([[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]])
delta=np.array([target[0],0,target[1]])-rot@np.array([anchor[0],0,anchor[2]])
def world(X):return ((X-origin*scale)@G.T)@rot.T+delta
datum=np.array([-54.,0.,119.2]);views=[]
def regularize(depth,valid,mask,rays,R,t,ref):
 # Reconstruct each observed ray in geographically aligned coordinates.
 X=world((rays*depth[:,:,None]-t)@R)
 cam=world(-R.T@t);dirs=(rays@R)@G.T@rot.T
 h,w=depth.shape;yy,xx=np.indices((h,w))
 ground=mask&(yy>({29:300,41:318,49:312}[ref]*w/768))
 wall=mask&~ground
 samples=X[valid&wall&(X[:,:,1]>.35)&(X[:,:,1]<27)]
 rng=np.random.default_rng(2026+ref);remain=samples.copy();planes=[]
 # Fit vertical masonry planes only to observed stereo points. Use multiple
 # robust planes to retain recesses and building corners rather than one flat wall.
 for k in range(9):
  if len(remain)<100:break
  small=remain[rng.choice(len(remain),min(len(remain),3500),replace=False)]
  best=None
  for _ in range(450):
   a,b=small[rng.choice(len(small),2,replace=False)][:,[0,2]]
   v=b-a;length=np.linalg.norm(v)
   if length<.7:continue
   n=np.array([v[1],-v[0]])/length;off=-n@a
   err=abs(small[:,[0,2]]@n+off);count=int((err<.23).sum())
   if best is None or count>best[0]:best=(count,n,off)
  if best is None:break
  _,n,off=best;sel=abs(remain[:,[0,2]]@n+off)<.23
  if sel.sum()<max(100,.035*len(samples)):break
  pts=remain[sel][:,[0,2]];_,_,vv=np.linalg.svd(pts-pts.mean(0),full_matrices=False);n=vv[-1];off=-n@pts.mean(0)
  planes.append((np.array([n[0],0,n[1]]),float(off),int(sel.sum())));remain=remain[abs(remain[:,[0,2]]@n+off)>.29]
 if not planes:return depth,valid,0,[]
 # Associate reliable samples with the nearest measured plane in 3D.
 errs=np.stack([abs(X@n+off) for n,off,count in planes]);lab=np.argmin(errs,0);e=np.min(errs,0)
 seed=valid&wall&(e<.35)
 dist,nearest=distance_transform_edt(~seed,return_indices=True)
 lab=lab[tuple(nearest)]
 rd=np.zeros_like(depth);good=np.zeros_like(valid)
 for i,(n,off,count) in enumerate(planes):
  den=dirs@n;val=-(cam@n+off)/np.where(abs(den)>1e-5,den,np.nan)
  region=wall&(lab==i)&(dist<35)&(val>1)&(val<36)
  # Preserve measured relief when it is close to the robust plane.
  corrected=np.clip(depth-val,-.12,.12)
  rd[region]=np.where(valid,val+corrected*.45,val)[region];good|=region
 # Ground is constrained by the fitted physical sidewalk plane; depth along
 # each ray follows y=0, with measured residuals preserved when consistent.
 den=dirs[:,:,1];ground_depth=-cam[1]/np.where(abs(den)>1e-5,den,np.nan)
 g=ground&(ground_depth>1)&(ground_depth<36)
 rd[g]=ground_depth[g]+np.where(valid,np.clip(depth-ground_depth,-.12,.12)*.3,0)[g];good|=g
 # Keep nearby raw validated samples only where no plane can explain them.
 residual=valid&~good;rd[residual]=depth[residual];good|=residual
 return rd,good,float((good&~valid).sum()/max(1,mask.sum())),[{'normal':n.tolist(),'offset':off,'inliers':count} for n,off,count in planes]
for st in stats:
 ref=st['reference'];a=np.load(root/f'dense-{ref}.npz');d=a['depth'];valid=a['valid'];mask=a['mask'];K=a['K'];R=a['R'];t=a['t'];rgb=a['rgb'].copy()
 h,w=d.shape;yy,xx=np.meshgrid(np.arange(h),np.arange(w),indexing='ij');rays=np.stack([xx,yy,np.ones_like(xx)],axis=2)@np.linalg.inv(K).T
 distance,nearest=distance_transform_edt(~valid,return_indices=True)
 # Fill small gaps only within annotated static surfaces. No invented depth
 # for regions with no nearby stereo evidence.
 stable=median_filter(d,size=3)
 fill=mask&(distance<=7)
 depth=np.where(valid,stable,stable[tuple(nearest)])
 X=(rays*depth[:,:,None]-t)@R
 p=world(X);fill&=(p[:,:,1]>-.65)&(p[:,:,1]<32)&(p[:,:,0]>-90)&(p[:,:,0]<-25)&(p[:,:,2]>102)&(p[:,:,2]<180)
 rgb[~mask]=0
 # Texture contains only the selected architecture/pavement mask.
 rgba=np.dstack([rgb,np.uint8(mask)*255]);tex=f'customs-walk-{ref}.webp';Image.fromarray(rgba).save('public/video/'+tex,quality=94,method=6)
 stride=2;arr=p[::stride,::stride];raw_ok=fill[::stride,::stride];rawq=np.rint((arr-datum)*100).astype(np.int16);rawq[~raw_ok]=-32768
 rd,regular,added,planes=regularize(d,valid,mask,rays,R,t,ref)
 rp=world((rays*rd[:,:,None]-t)@R);regular&=(rp[:,:,1]>-.65)&(rp[:,:,1]<32)&(rp[:,:,0]>-90)&(rp[:,:,0]<-25)&(rp[:,:,2]>102)&(rp[:,:,2]<180)
 arr=rp[::stride,::stride];ok=regular[::stride,::stride];q=np.rint((arr-datum)*100).astype(np.int16);q[~ok]=-32768
 cam=world(-R.T@t);fwd=(R.T@np.array([0,0,1.]))@G.T@rot.T;up=(R.T@np.array([0,-1,0.]))@G.T@rot.T
 views.append({'frame':ref,'texture':tex,'height':int(q.shape[0]),'width':int(q.shape[1]),'sourceSize':[w,h],'sample0':[0,0],'stride':stride,'positionsGzipCM':base64.b64encode(gzip.compress(q.astype('<i2').tobytes(),mtime=0)).decode(),'camera':cam.tolist(),'forward':fwd.tolist(),'up':up.tolist(),'verticalFov':float(np.degrees(2*np.arctan(h/(2*K[1,1])))),'directSupport':st['support_fraction'],'packedValid':int(ok.sum()),'rawPackedValid':int(raw_ok.sum()),'positionsRawGzipCM':base64.b64encode(gzip.compress(rawq.astype('<i2').tobytes(),mtime=0)).decode(),'planeAddedFraction':added,'estimatedPlanes':planes})
 print(ref,'packed',ok.sum(),'raw',raw_ok.sum(),'planeAdded',added,'planes',len(planes),'camera',cam,flush=True)
out={'datum':datum.tolist(),'views':views,'stats':stats,'registration':{'gate_points':len(P),'gate_inliers':n,'gate_plane_slope':m,'local_gate_median':anchor.tolist(),'target_gate_xz':target.tolist(),'yaw_degrees':float(np.degrees(theta)),'translation':delta.tolist(),'metric_scale':scale,'warning':'Scale based on assumed camera height; one mapped gate anchor and local wall bearing, not a survey. Meshes remain incomplete.'}}
Path('data/reconstruction/customs-walk-dense.json').write_text(json.dumps(out,separators=(',',':'))+'\n')

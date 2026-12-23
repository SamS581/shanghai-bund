"""Pack measured extended video surfaces and a conservative plane-regularized variant."""
import sys,json,base64,gzip,numpy as np,cv2
from pathlib import Path
from scipy.ndimage import distance_transform_edt,median_filter
from PIL import Image,ImageDraw
root=Path(sys.argv[1]);stats=json.load(open(root/'dense-results.json'));track=json.load(open('data/reconstruction/corrected-street-track.json'));A=np.array(track['southCorrectedRotation']);T=np.array(track['southCorrectedTranslation'])
def world(X):return X@A.T+T
datum=np.array([0.,0.,300.]);views=[]
hd=Path(sys.argv[2]) if len(sys.argv)>2 else None
# SIMPLE_RADIAL coefficient from the registered source camera.
if hd:
 import pycolmap as c
 camera=next(iter(c.Reconstruction(sys.argv[3]).cameras.values()));radial=camera.params[-1]
# Tighten pavement masks after inspecting source samples. Do not bake visitors
# into the static geometry. Normalized bounds are in the rectified frame.
ground_rings={
 21:[(.15,.99),(.24,.72),(.43,.63),(.60,.76),(.82,.99)],
 41:[(.32,.99),(.42,.8),(.53,.68),(.69,.80),(.92,.99)],
 51:[(.18,.99),(.24,.85),(.36,.75),(.55,.87),(.77,.99)],
 71:[(.22,.99),(.29,.79),(.42,.68),(.48,.82),(.65,.99)]}
def tighten_ground(ref,ground):
 h,w=ground.shape;im=Image.new('L',(w,h),0);
 if ref not in ground_rings:return ground
 ImageDraw.Draw(im).polygon([(int(x*w),int(y*h)) for x,y in ground_rings[ref]],fill=255)
 return ground&(np.array(im)>0)

def regularize(depth,valid,mask,rays,R,t,ref,wall,ground):
 # Reconstruct each observed ray in geographically aligned coordinates.
 X=world((rays*depth[:,:,None]-t)@R)
 cam=world(-R.T@t);dirs=(rays@R)@A.T
 h,w=depth.shape;yy,xx=np.indices((h,w))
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
  region=wall&(lab==i)&(dist<25)&(val>1)&(val<55)
  # Preserve measured relief when it is close to the robust plane.
  corrected=np.clip(depth-val,-.12,.12)
  rd[region]=np.where(valid,val+corrected*.45,val)[region];good|=region
 # Ground is constrained by the fitted physical sidewalk plane; depth along
 # each ray follows y=0, with measured residuals preserved when consistent.
 den=dirs[:,:,1];ground_depth=-cam[1]/np.where(abs(den)>1e-5,den,np.nan)
 g=ground&(ground_depth>1)&(ground_depth<55)
 rd[g]=ground_depth[g]+np.where(valid,np.clip(depth-ground_depth,-.12,.12)*.3,0)[g];good|=g
 # Keep nearby raw validated samples only where no plane can explain them.
 residual=valid&~good;rd[residual]=depth[residual];good|=residual
 return rd,good,float((good&~valid).sum()/max(1,mask.sum())),[{'normal':n.tolist(),'offset':off,'inliers':count} for n,off,count in planes]
for st in stats:
 ref=st['reference'];a=np.load(root/f'dense-{ref}.npz');d=a['depth'];valid=a['valid'];mask=a['mask'];K=a['K'];R=a['R'];t=a['t'];rgb=a['rgb'].copy();wall=a['wall'];ground=tighten_ground(ref,a['ground']);mask=wall|ground;valid=valid&mask;st['packed_static_mask_pixels']=int(mask.sum());st['packed_direct_support_fraction']=float(valid.sum()/mask.sum())
 h,w=d.shape;yy,xx=np.meshgrid(np.arange(h),np.arange(w),indexing='ij');rays=np.stack([xx,yy,np.ones_like(xx)],axis=2)@np.linalg.inv(K).T
 distance,nearest=distance_transform_edt(~valid,return_indices=True)
 # Fill small gaps only within annotated static surfaces. No invented depth
 # for regions with no nearby stereo evidence.
 stable=median_filter(d,size=3)
 fill=mask&(distance<=7)
 depth=np.where(valid,stable,stable[tuple(nearest)])
 X=(rays*depth[:,:,None]-t)@R
 p=world(X);fill&=(p[:,:,1]>-.65)&(p[:,:,1]<52)&(p[:,:,0]>-100)&(p[:,:,0]<120)&(p[:,:,2]>210)&(p[:,:,2]<430)
 rgb[~mask]=0
 # Texture contains only the selected architecture/pavement mask.
 rgba=np.dstack([rgb,np.uint8(mask)*255]);tex=f'overlap-walk-{ref}.webp'
 if hd and (hd/f'ref-{ref}.jpg').exists():
  source=cv2.imread(str(hd/f'ref-{ref}.jpg'));tw,th=960,540;source=cv2.resize(source,(tw,th),interpolation=cv2.INTER_AREA)
  k2=K.copy();k2[:2]*=tw/w;maps=cv2.initUndistortRectifyMap(k2,np.array([radial,0,0,0,0]),None,k2,(tw,th),cv2.CV_32FC1)
  high=cv2.cvtColor(cv2.remap(source,*maps,cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB);alpha=cv2.resize(np.uint8(mask)*255,(tw,th),interpolation=cv2.INTER_NEAREST);high[alpha==0]=0;rgba=np.dstack([high,alpha])
 Image.fromarray(rgba).save('public/video/'+tex,quality=89 if hd else 91,method=6)
 stride=2;arr=p[::stride,::stride];raw_ok=fill[::stride,::stride];rawq=np.rint((arr-datum)*100).astype(np.int16);rawq[~raw_ok]=-32768
 rd,regular,added,planes=regularize(d,valid,mask,rays,R,t,ref,wall,ground)
 rp=world((rays*rd[:,:,None]-t)@R);regular&=(rp[:,:,1]>-.65)&(rp[:,:,1]<52)&(rp[:,:,0]>-100)&(rp[:,:,0]<120)&(rp[:,:,2]>210)&(rp[:,:,2]<430)
 arr=rp[::stride,::stride];ok=regular[::stride,::stride];q=np.rint((arr-datum)*100).astype(np.int16);q[~ok]=-32768
 cam=world(-R.T@t);fwd=(R.T@np.array([0,0,1.]))@A.T;up=(R.T@np.array([0,-1,0.]))@A.T
 views.append({'frame':ref,'texture':tex,'height':int(q.shape[0]),'width':int(q.shape[1]),'sourceSize':[w,h],'sample0':[0,0],'stride':stride,'positionsGzipCM':base64.b64encode(gzip.compress(q.astype('<i2').tobytes(),mtime=0)).decode(),'camera':cam.tolist(),'forward':fwd.tolist(),'up':up.tolist(),'verticalFov':float(np.degrees(2*np.arctan(h/(2*K[1,1])))),'directSupport':st['packed_direct_support_fraction'],'packedValid':int(ok.sum()),'rawPackedValid':int(raw_ok.sum()),'positionsRawGzipCM':base64.b64encode(gzip.compress(rawq.astype('<i2').tobytes(),mtime=0)).decode(),'planeAddedFraction':added,'estimatedPlanes':planes})
 print(ref,'packed',ok.sum(),'raw',raw_ok.sum(),'planeAdded',added,'planes',len(planes),'camera',cam,flush=True)
out={'datum':datum.tolist(),'views':views,'stats':stats,'registration':{'warning':'Scale and alignment from v0.48 named façade controls. Cross-track placement improved but remains approximate.'}}
Path('data/reconstruction/local-overlap-dense.json').write_text(json.dumps(out,separators=(',',':'))+'\n')

"""CPU facade-plane sweep using the four registered real photographs.
Run from repo root: python scripts/dense_telegraph_sweep.py MODEL_DIR IMAGE_DIR
"""
import sys,json,base64
from pathlib import Path
import numpy as np,cv2,pycolmap as c
from scipy.ndimage import gaussian_filter,median_filter
from scipy.spatial import cKDTree
r=c.Reconstruction(sys.argv[1]);root=Path(sys.argv[2]);out=Path('data/reconstruction')
t=json.loads((out/'telegraph-alignment.json').read_text())['transform'];S=float(t['scale'])
B=np.array(t['basis_sfm']);C=np.array(t['world_basis']);center=np.array(t['world_center']);shift=np.array(t['local_shift']);origin=np.array(t['origin_sfm'])
prior=json.loads((out/'telegraph-capture-relief.json').read_text())
coef=np.array(prior['stats']['plane_fit'])
# 5 cm local grid. All photos are warped directly into the facade coordinate system.
nx,ny=588,438;u=np.linspace(prior['minU'],prior['maxU'],nx);y=np.linspace(prior['minY'],prior['maxY'],ny);U,Y=np.meshgrid(u,y)
base=U*coef[0]+Y*coef[1]+coef[2]
grid=np.stack((U,Y,base),axis=-1);sfm0=(grid+shift)@B.T/S+origin
camdata=[]
for im in sorted(r.images.values(),key=lambda i:i.name):
 cam=r.cameras[im.camera_id];pose=im.cam_from_world();R=pose.rotation.matrix();T=pose.translation
 pic=cv2.imread(str(root/im.name));pic=cv2.resize(pic,(2016,1512),interpolation=cv2.INTER_AREA)
 # use luminance + normalized local gradients, insensitive to exposure offsets.
 gray=cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY).astype('float32')/255
 camdata.append((im.name,np.float32(sfm0@R.T+T),np.float32(B[:,2]@R.T/S),np.float32(cam.params),gray,pic))
def warp(cam,d,color=False):
 name,x,n,p,gray,pic=cam
 q=x+n*d;xy=q[:,:,:2]/q[:,:,2,None];rho=(xy**2).sum(2)
 rad=(1+p[3]*rho);uv=(xy*rad[:,:,None]*p[0]+p[1:3])*.5
 return cv2.remap(pic if color else gray,uv[:,:,0].astype('float32'),uv[:,:,1].astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
def localnorm(im):
 mean=cv2.boxFilter(im,-1,(9,9));sq=cv2.boxFilter(im*im,-1,(9,9))
 return (im-mean)/np.sqrt(np.maximum(sq-mean**2,.00018))
def cost(a,b):
 diff=np.abs(a-b)
 return cv2.boxFilter(np.minimum(diff,2.5),-1,(7,7))
levels=np.linspace(-1.2,1.2,81)
costs=np.empty((len(levels),ny,nx),dtype='float32')
# Estimate which projected pixels have enough photometric information.
g=warp(camdata[1],0);texture=np.sqrt(np.maximum(cv2.boxFilter(g*g,-1,(9,9))-cv2.boxFilter(g,-1,(9,9))**2,0))
for i,z in enumerate(levels):
 im=[localnorm(warp(c,z)) for c in camdata]
 # 01 has the widest baseline and controls depth; others provide occlusion checks.
 costs[i]=.72*cost(im[1],im[0])+.14*cost(im[1],im[2])+.14*cost(im[1],im[3])+.006*abs(z)
 if i%20==0:print(i,z,flush=True)
# Use the second-best cost outside a +/- 0.09 m basin for a discrimination score.
ix=np.argmin(costs,axis=0);best=np.take_along_axis(costs,ix[None],0)[0]
near=np.abs(np.arange(len(levels))[:,None,None]-ix[None])<=3
second=np.min(np.where(near,np.inf,costs),axis=0)
confidence=np.clip((second-best)/.065,0,1)*np.clip(texture/.04,0,1)*np.clip((.9-best)/.6,0,1)
depth=levels[ix]
# Quadratic subplane interpolation when there is a proper local minimum.
l=np.take_along_axis(costs,np.maximum(ix-1,0)[None],0)[0];rr=np.take_along_axis(costs,np.minimum(ix+1,len(levels)-1)[None],0)[0]
offset=np.clip((l-rr)/(2*np.maximum(l+rr-2*best,1e-7)),-.5,.5)
depth=depth+offset*(levels[1]-levels[0])
confidence[(ix==0)|(ix==len(levels)-1)]=0
# Sparse data is a sanity check only; dense sweep never uses individual points.
pts=list(r.points3D.values());q=(np.array([p.xyz for p in pts])-origin)@B*S-shift
res=q[:,2]-(q[:,0]*coef[0]+q[:,1]*coef[1]+coef[2]);keep=(q[:,0]>u.min())&(q[:,0]<u.max())&(q[:,1]>y.min())&(q[:,1]<y.max())&(abs(res)<1.1)&np.array([p.track.length()>=3 for p in pts])
qi=q[keep];rtrue=res[keep];ixs=np.rint((qi[:,0]-u[0])/(u[1]-u[0])).astype(int);iys=np.rint((qi[:,1]-y[0])/(y[1]-y[0])).astype(int)
err=depth[iys,ixs]-rtrue;cf=confidence[iys,ixs];valid=cf>.20
# Estimate visible support, then gently interpolate supported observations.
w=gaussian_filter(confidence,1.4);v=gaussian_filter(depth*confidence,1.4)
filtered=np.divide(v,w,out=np.zeros_like(v),where=w>1e-5)
# Use prior sparse relief only for unsupported locations; preserve provenance.
old=np.frombuffer(base64.b64decode(prior['depthMillimetersLE']),'<i2').reshape(prior['ny'],prior['nx'])/1e3
old=cv2.resize(old.astype('float32'),(nx,ny),interpolation=cv2.INTER_LINEAR)
blend=np.clip(w/.25,0,1)
final=np.clip(filtered*blend+old*(1-blend),-1.15,1.15)
# Downsample the render grid to 10 cm (approximately 128k triangles).
NX,NY=294,219;du=np.linspace(u[0],u[-1],NX);dy=np.linspace(y[0],y[-1],NY);DU,DY=np.meshgrid(du,dy)
z=cv2.resize(final.astype('float32'),(NX,NY),interpolation=cv2.INTER_AREA);con=cv2.resize(w.astype('float32'),(NX,NY),interpolation=cv2.INTER_AREA)
# Texture coordinates in original registered photo 02.
loc=np.stack((DU,DY,DU*coef[0]+DY*coef[1]+coef[2]+z),axis=-1)
sfm=(loc+shift)@B.T/S+origin
im=next(a for a in r.images.values() if a.name=='02.jpg');cam=r.cameras[im.camera_id];pose=im.cam_from_world()
xc=sfm.reshape(-1,3)@pose.rotation.matrix().T+pose.translation
pix=cam.img_from_cam(xc);uv=pix/np.array([cam.width,cam.height]);uv[:,1]=1-uv[:,1]
def enc(a):return base64.b64encode(a.tobytes()).decode()
stats={'levels':len(levels),'grid':[nx,ny],'render_vertices':NX*NY,'render_triangles':2*(NX-1)*(NY-1),'confidence_over_0_2_fraction':float((confidence>.2).mean()),'comparison_sparse_points':int(len(err)),'comparison_confident_sparse_points':int(valid.sum()),'comparison_median_absolute_error_m_all':float(np.median(abs(err))),'comparison_median_absolute_error_m_confident':float(np.median(abs(err[valid]))) if valid.any() else None,'display_depth_min_max_m':[float(z.min()),float(z.max())],'note':'Sparse comparison is consistency with the same four-image reconstruction, not independent survey accuracy.'}
data={'source':'Chainwit., four real registered CC BY 4.0 photos, CPU plane sweep and regularized fallback','nx':NX,'ny':NY,'minU':float(du[0]),'maxU':float(du[-1]),'minY':float(dy[0]),'maxY':float(dy[-1]),'worldCenter':center.tolist(),'worldRight':C[:,0].tolist(),'worldNormal':C[:,2].tolist(),'depthMillimetersLE':enc(np.round(z*1000).astype('<i2')),'uv16LE':enc(np.round(np.clip(uv,0,1)*65535).astype('<u2')),'confidence8':enc(np.round(np.clip(con,0,1)*255).astype('u1')),'stats':stats}
(out/'telegraph-capture-dense.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
cv2.imwrite('/tmp/bund-dense-depth.png',cv2.applyColorMap(np.uint8(np.clip((depth+1.2)/2.4*255,0,255)),cv2.COLORMAP_TURBO))
cv2.imwrite('/tmp/bund-dense-confidence.png',np.uint8(confidence*255))
cv2.imwrite('/tmp/bund-dense-relief.png',cv2.applyColorMap(np.uint8(np.clip((final+1.2)/2.4*255,0,255)),cv2.COLORMAP_TURBO))
print(json.dumps(stats,indent=2))

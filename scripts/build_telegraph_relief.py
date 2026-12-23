"""Regularize the registered sparse Telegraph capture into a 2.5D facade.
The mesh uses measured sparse relief where supported, planar fallback where
unsupported, and the same registered camera texture. Not dense photogrammetry.
"""
from pathlib import Path
import json,sys,base64
import numpy as np,pycolmap as c
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
r=c.Reconstruction(sys.argv[1]);out=Path(sys.argv[2]);t=json.loads((out/'telegraph-alignment.json').read_text())['transform'];S=float(t['scale'])
B=np.array(t['basis_sfm']);C=np.array(t['world_basis']);center=np.array(t['world_center']);shift=np.array(t['local_shift']);origin=np.array(t['origin_sfm'])
points=list(r.points3D.values());xyz=np.array([p.xyz for p in points]);local=(xyz-origin)@B*S-shift
# Restrict to facade interior and multi-view tracks; fit a robust low-frequency
# plane correction instead of passing through the slight SfM tilt.
keep=(abs(local[:,0])<=14.6)&(local[:,1]>=.8)&(local[:,1]<=22.5)&(abs(local[:,2])<=1.8)&np.array([p.track.length()>=3 for p in points])
q=local[keep];A=np.c_[q[:,:2],np.ones(len(q))]
valid=np.ones(len(q),bool)
for _ in range(5):
 coef=np.linalg.lstsq(A[valid],q[valid,2],rcond=None)[0]
 res=q[:,2]-A@coef;med=np.median(res);mad=1.4826*np.median(abs(res-med));valid=np.abs(res-med)<max(.18,2.5*mad)
res=np.clip(q[:,2]-A@coef,-.85,.85)
# Fixed regular grid, about 0.20 m sampling.
nx,ny=148,110;u=np.linspace(-14.64,14.64,nx);y=np.linspace(.75,22.55,ny);U,Y=np.meshgrid(u,y)
coords=np.c_[U.ravel(),Y.ravel()];dist,idx=cKDTree(q[:,:2]).query(coords,k=12,distance_upper_bound=.65)
valid=np.isfinite(dist);safe=np.where(valid,idx,0)
weights=np.exp(-np.where(valid,dist,99)**2/(.26**2))*valid
vals=res[safe];summed=weights.sum(axis=1)
raw=np.divide((weights*vals).sum(axis=1),summed,out=np.zeros_like(summed),where=summed>1e-8)
conf=np.clip(1-dist[:,0]/.65,0,1)*np.clip(valid.sum(axis=1)/4,0,1)
# Smooth the sparse evidence, then fade to an explicitly estimated plane.
den=gaussian_filter(conf.reshape(ny,nx),.9)
numer=gaussian_filter((raw*conf).reshape(ny,nx),.9)
smooth=np.divide(numer,den,out=np.zeros_like(den),where=den>1e-5)
relief=np.clip(smooth*den,-.75,.75);confidence=np.clip(den,0,1)
# UV: project reconstructed (pre-detrending) surface into registered camera 02.
d_original=(np.c_[coords,np.ones(len(coords))]@coef)+relief.ravel()
loc_original=np.c_[coords,d_original];sfm=(loc_original+shift)@B.T/S+origin
im=next(a for a in r.images.values() if a.name=='02.jpg');cam=r.cameras[im.camera_id];pose=im.cam_from_world();xcam=sfm@pose.rotation.matrix().T+pose.translation
pix=cam.img_from_cam(xcam);uv=pix/np.array([cam.width,cam.height]);uv[:,1]=1-uv[:,1]
# Keep coordinates representable as simple little endian integer buffers.
uv=np.round(np.clip(uv,0,1)*65535).astype('<u2')
def enc(a):return base64.b64encode(a.tobytes()).decode()
grid={'source':'Chainwit., CC BY 4.0, four-view sparse reconstruction regularized with planar fallback','nx':nx,'ny':ny,'minU':float(u[0]),'maxU':float(u[-1]),'minY':float(y[0]),'maxY':float(y[-1]),'worldCenter':center.tolist(),'worldRight':C[:,0].tolist(),'worldNormal':C[:,2].tolist(),'depthMillimetersLE':enc(np.round(relief*1000).astype('<i2')),'uv16LE':enc(uv),'confidence8':enc(np.round(confidence*255).astype('u1')),'stats':{'vertices':nx*ny,'triangles':2*(nx-1)*(ny-1),'confidence_over_0_3_fraction':round(float((confidence>.3).mean()),3),'observed_depth_residual_5_95_m':np.round(np.percentile(res,[5,95]),3).tolist(),'display_depth_min_max_m':[round(float(relief.min()),3),round(float(relief.max()),3)],'plane_fit':coef.tolist()}}
(out/'telegraph-capture-relief.json').write_text(json.dumps(grid,separators=(',',':'))+'\n');print(json.dumps(grid['stats'],indent=2))

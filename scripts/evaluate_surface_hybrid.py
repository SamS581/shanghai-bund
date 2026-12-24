"""Independent novel-view benchmark of an observed pavement and Gaussian field.
A real fitted plane supplies depth and opaque color only where multiple training
images agree. The holdout image and masks are used solely for scoring.
"""
import argparse,ctypes as C,json,pathlib
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
import torch
import train_photoreal_adaptive as base
class SurfaceRaster:
    surface=None; depth=None
    @staticmethod
    def apply(p,bg,w,h):
        lib=base.load_raster();lib.raster_forward_surface.argtypes=[C.c_void_p]*6+[C.c_int]
        arr=p.detach().contiguous().numpy()
        out=np.empty((h,w,3),np.float32); trans=np.empty((h,w),np.float32)
        handle=lib.raster_init(base.addr(arr),len(arr),w,h,16)
        try:
            lib.raster_forward_surface(handle,base.addr(arr),base.addr(SurfaceRaster.surface),base.addr(SurfaceRaster.depth),base.addr(out),base.addr(trans),base.THREADS)
        finally:lib.raster_free(handle)
        return torch.from_numpy(out),torch.from_numpy(trans)
def atlas_render(row,side,origin,g,rgba):
    _,V,K,*_=row;R=V[:3,:3];t=V[:3,3];C=-R.T@t+origin
    yy,xx=np.meshgrid(np.arange(side),np.arange(side),indexing='ij')
    cam=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],-1)
    ray=cam@R
    a,b,c=g['planeYXZ'];den=ray[...,1]-a*ray[...,0]-b*ray[...,2]
    lam=(a*C[0]+b*C[2]+c-C[1])/np.where(abs(den)>1.e-8,den,1.e-8)
    point=C+ray*lam[...,None];x0,z0,*_=g['boundsXZ'];q=g['texelM']
    coords=np.stack([(point[...,2]-z0)/q-.5,(point[...,0]-x0)/q-.5])
    res=np.stack([map_coordinates(rgba[...,i],coords,order=1,mode='constant',cval=0,prefilter=False) for i in range(4)],-1)
    valid=(res[...,3]>.995)&(lam>.05)&(lam<10000)
    rgb=np.where(valid[...,None],res[...,:3],np.array([.42,.44,.47])).astype(np.float32)
    depth=np.where(valid,lam,np.inf).astype(np.float32)
    return np.ascontiguousarray(rgb),np.ascontiguousarray(depth),valid
def main():
    ap=argparse.ArgumentParser();ap.add_argument('dataset');ap.add_argument('model');ap.add_argument('atlas');ap.add_argument('output');ap.add_argument('--side',type=int,default=768);ap.add_argument('--band',type=float,default=.18);args=ap.parse_args()
    torch.set_num_threads(4);out=pathlib.Path(args.output);out.mkdir(parents=True,exist_ok=True);atlas=pathlib.Path(args.atlas)
    g=json.load(open(atlas/'manifest.json'));rgba=np.asarray(Image.open(atlas/'ground-native.png').convert('RGBA'),dtype=np.float32)/255
    rows,m=base.data(args.dataset,'holdout',args.side);origin=np.array(m['worldOriginM']);p,step=base.load(args.model,'cpu')
    xyz=p['means'].detach().numpy()+origin;ax,b,c=g['planeYXZ'];x0,z0,*_=g['boundsXZ'];q=g['texelM']
    u=np.floor((xyz[:,0]-x0)/q).astype(int);v=np.floor((xyz[:,2]-z0)/q).astype(int)
    inside=(u>=1)&(u<rgba.shape[1]-1)&(v>=1)&(v<rgba.shape[0]-1);ind=np.flatnonzero(inside)
    inside[ind]=np.logical_and.reduce([rgba[v[ind]+dv,u[ind]+du,3]>.995 for dv in [-1,0,1] for du in [-1,0,1]])
    suppress=inside&(abs(xyz[:,1]-(ax*xyz[:,0]+b*xyz[:,2]+c))<=args.band)
    keep=~suppress;filtered=base.params({k:w.detach()[keep] for k,w in p.items()},'cpu')
    results=[];base.TiledCPU=SurfaceRaster
    with torch.no_grad():
        for row in rows:
            rgb,depth,valid=atlas_render(row,args.side,origin,g,rgba);SurfaceRaster.surface=rgb;SurfaceRaster.depth=depth
            pred,tr,_=base.render(filtered,row,args.side,'cpu','cpu',2)
            target,mask=base.get_image(row,args.side,'cpu');res=base.metrics(pred,tr,target,mask)
            res.update(name=row[0],atlasPixels=int(valid.sum()),photoId=row[-1]['photoId'],heading=row[-1]['heading'],pitch=row[-1]['pitch'])
            results.append(res);print(json.dumps(res),flush=True)
            Image.fromarray((pred.numpy().clip(0,1)*255+.5).astype(np.uint8)).save(out/(row[0][:-4]+'-render.jpg'),quality=92)
    agg={k:float(np.mean([r[k] for r in results if r[k] is not None])) for k in ['mae','psnr','coverage','covered_mae','ssim']}
    (out/'metrics.json').write_text(json.dumps(dict(model=pathlib.Path(args.model).name,side=args.side,points=len(p['means']),removed=int(suppress.sum()),band=args.band,aggregate=agg,views=results,limits='Opaque fitted pavement only at training-supported texels, Gaussian-center depth test; no withheld RGB used for composition.'),indent=2));print(agg)
if __name__=='__main__':main()

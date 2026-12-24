"""Masked adaptive 3DGS quality pilot. CPU-native tiled reference + optional gsplat.
Train and evaluate are separate commands: the training command never reads holdout RGB.
Coordinates: COLMAP camera (right, down, forward), local metric world, quaternion WXYZ.
"""
import argparse, ctypes as C, json, math, os, pathlib, random, subprocess, time
import numpy as np
from PIL import Image
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

HERE=pathlib.Path(__file__).resolve().parent
C0=.28209479177387814
THREADS=min(8,os.cpu_count() or 4)
LIB=None
def load_raster():
    global LIB
    if LIB is None:
        src=HERE/'photoreal_cpu_raster.cpp'
        so=pathlib.Path(os.environ.get('BUND_CPU_RASTER','/tmp/bund_photoreal_cpu.so'))
        if not so.exists() or so.stat().st_mtime<src.stat().st_mtime:
            subprocess.run(['g++','-O3','-march=native','-std=c++17','-fopenmp','-shared','-fPIC',str(src),'-o',str(so)],check=True)
        lib=C.CDLL(str(so)); fp=C.c_void_p; i=C.c_int
        lib.raster_init.argtypes=[fp,i,i,i,i];lib.raster_init.restype=fp
        lib.raster_forward.argtypes=[fp,fp,fp,fp,fp,i]
        lib.raster_backward.argtypes=[fp,fp,fp,fp,fp,i]
        lib.raster_free.argtypes=[fp]
        LIB=lib
    return LIB
def addr(a): return a.ctypes.data
class TiledCPU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, bg, width, height):
        lib=load_raster();arr=p.detach().contiguous().numpy();b=bg.detach().contiguous().numpy()
        out=np.empty((height,width,3),np.float32); trans=np.empty((height,width),np.float32)
        handle=lib.raster_init(addr(arr),len(arr),width,height,16)
        try: lib.raster_forward(handle,addr(arr),addr(b),addr(out),addr(trans),THREADS)
        finally: lib.raster_free(handle)
        ctx.save_for_backward(p,torch.from_numpy(out));ctx.wh=(width,height)
        trans_tensor=torch.from_numpy(trans);ctx.mark_non_differentiable(trans_tensor)
        return torch.from_numpy(out),trans_tensor
    @staticmethod
    def backward(ctx, grad, _):
        p,out=ctx.saved_tensors;w,h=ctx.wh
        arr=p.detach().contiguous().numpy();o=out.numpy();go=grad.contiguous().numpy();gp=np.empty_like(arr);lib=load_raster()
        handle=lib.raster_init(addr(arr),len(arr),w,h,16)
        try: lib.raster_backward(handle,addr(arr),addr(o),addr(go),addr(gp),THREADS)
        finally: lib.raster_free(handle)
        return torch.from_numpy(gp),None,None,None

def quat_matrix(q):
    q=torch.nn.functional.normalize(q,dim=-1);w,x,y,z=q.unbind(-1)
    return torch.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],-1).reshape(-1,3,3)
def sh_basis(d):
    x,y,z=d.unbind(-1)
    return torch.stack([x*0+C0,-.4886025119*y,.4886025119*z,-.4886025119*x,
        1.0925484306*x*y,-1.0925484306*y*z,.3153915653*(2*z*z-x*x-y*y),
        -1.0925484306*x*z,.5462742153*(x*x-y*y)],-1)
def read_seed(path):
    with open(path,'rb') as f:
        h=[]
        while True:
            line=f.readline()
            if not line: raise ValueError('invalid PLY')
            h.append(line)
            if line.strip()==b'end_header':break
        a=np.fromfile(f,dtype=np.dtype([('xyz','<f4',(3,)),('rgb','u1',(3,))]))
    return a['xyz'].copy(),a['rgb'].copy().astype(np.float32)/255

def data(root,role,side):
    root=pathlib.Path(root);m=json.load(open(root/'manifest.json'));part=root/role
    camera=np.loadtxt(part/'sparse/0/cameras.txt',dtype=str,ndmin=2)[0];fx,fy,cx,cy=map(float,camera[4:8])
    sx=side/int(camera[2]);sy=side/int(camera[3]);K=np.array([[fx*sx,0,(cx+.5)*sx-.5],[0,fy*sy,(cy+.5)*sy-.5],[0,0,1]],np.float32)
    rows=[]
    for v in m['views']:
        if v['role']!=role: continue
        name=v['name'];q=np.array(v['quatWXYZ']);R=Rotation.from_quat(q[[1,2,3,0]]).as_matrix().astype(np.float32);t=np.array(v['translation'],np.float32)
        V=np.eye(4,dtype=np.float32);V[:3,:3]=R;V[:3,3]=t
        mask=part/'masks'/(name+'.png')
        if not mask.exists():mask=part/'masks'/(pathlib.Path(name).stem+'.png')
        rows.append((name,V,K,part/'images'/name,mask,v))
    assert rows,role
    return rows,m
def get_image(row,side,device):
    _,_,_,path,mask,_=row
    image=np.array(Image.open(path).convert('RGB').resize((side,side),Image.Resampling.LANCZOS),np.float32)/255
    # conservative mask reduction avoids dynamic edge leakage from resampling.
    m=np.array(Image.open(mask).convert('L').resize((side,side),Image.Resampling.BOX))==255
    return torch.from_numpy(image).to(device),torch.from_numpy(m).to(device)
def init(root,device,max_seeds,seed):
    a,b=read_seed(pathlib.Path(root)/'train/sparse/0/points3D.ply')
    finite=np.isfinite(a).all(1);a,b=a[finite],b[finite]
    if len(a)>max_seeds:
        ids=np.random.default_rng(seed).choice(len(a),max_seeds,replace=False);a,b=a[ids],b[ids]
    nn=cKDTree(a).query(a,k=4,workers=THREADS)[0][:,1:]
    distance=np.linalg.norm(a,axis=1)
    scale=np.minimum(np.maximum(np.sqrt(np.mean(nn**2,axis=1))*.75,.005),np.maximum(2,distance*.02)).astype(np.float32)
    rot=np.zeros((len(a),4),np.float32);rot[:,0]=1
    sh=np.zeros((len(a),9,3),np.float32);sh[:,0]=(b-.5)/C0
    return params(dict(means=a,scales=np.repeat(np.log(scale)[:,None],3,1),quats=rot,
        opacities=np.full(len(a),-1.39,np.float32),sh=sh),device)
def params(mapping,device):
    return {k:torch.nn.Parameter(torch.as_tensor(v,device=device).float()) for k,v in mapping.items()}
def render(p,row,side,device,backend,degree):
    _,V,K,*_=row;V=torch.as_tensor(V,device=device);K=torch.as_tensor(K,device=device)
    bg=torch.tensor([.42,.44,.47],device=device)
    if backend=='gsplat':
        from gsplat import rasterization
        col,alpha,meta=rasterization(p['means'],p['quats'],p['scales'].exp(),p['opacities'].sigmoid(),
            p['sh'][:,:((degree+1)**2)],V[None],K[None],side,side,sh_degree=degree,
            packed=True, backgrounds=bg[None], near_plane=.05, eps2d=.3, render_mode='RGB')
        means2d=meta['means2d'];info=(meta['gaussian_ids'].long(),means2d)
        if means2d.requires_grad: means2d.retain_grad()
        return col[0],1-alpha[0,...,0],info
    # Projection and covariance use full trainable quaternions and scale,
    # standard EWA perspective Jacobian, with a 0.3 px^2 low-pass filter.
    R=V[:3,:3];t=V[:3,3];pc=p['means']@R.T+t
    with torch.no_grad():
        z=pc[:,2];s=p['scales'].exp().amax(1)
        tanx=(side*.5/K[0,0]);tany=(side*.5/K[1,1])
        keep=(z>.05)&(pc[:,0].abs()<z*1.4*tanx)&(pc[:,1].abs()<z*1.4*tany)
        ids=keep.nonzero().flatten()
    cp=pc[ids];x,y,z=cp.unbind(1);fx,fy=K[0,0],K[1,1]
    uv=torch.stack([fx*x/z+K[0,2],fy*y/z+K[1,2]],-1)
    if uv.requires_grad:uv.retain_grad()
    zeros=torch.zeros_like(z)
    # Bound off-axis Jacobian as in production EWA splatting; very near offscreen points otherwise become enormous.
    jx=(x/z).clamp(-1.3*side*.5/fx,1.3*side*.5/fx);jy=(y/z).clamp(-1.3*side*.5/fy,1.3*side*.5/fy)
    J=torch.stack([fx/z,zeros,-fx*jx/z,zeros,fy/z,-fy*jy/z],-1).reshape(-1,2,3)
    A=J@R@quat_matrix(p['quats'][ids]);A=A*p['scales'][ids].exp()[:,None,:]
    cov=A@A.transpose(-1,-2)+torch.eye(2,device=device)*.3
    a,b,c=cov[:,0,0],cov[:,0,1],cov[:,1,1];det=(a*c-b*b).clamp_min(1e-10)
    conic=torch.stack([c/det,-b/det,a/det],-1)
    center=-R.T@t;dirs=torch.nn.functional.normalize(p['means'][ids]-center,dim=-1)
    n=(degree+1)**2;rgb=(.5+(p['sh'][ids,:n]*sh_basis(dirs)[:,:n,None]).sum(1)).clamp(0,1)
    pack=torch.cat([uv,conic,p['opacities'][ids,None].sigmoid(),rgb,z[:,None]],-1)
    im,tr=TiledCPU.apply(pack,bg,side,side)
    return im,tr,(ids,uv)

def save(p,path,step,extra={}):
    a={k:v.detach().cpu().numpy() for k,v in p.items()};a['step']=np.array(step);a['meta']=np.array(json.dumps(extra))
    tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**a);tmp.replace(path)
def load(path,device):
    with np.load(path) as f:return params({k:f[k] for k in ['means','scales','quats','opacities','sh']},device),int(f['step'])
RATES={'means':.002,'scales':.006,'quats':.002,'opacities':.025,'sh':.0025}
def optim(p):
    return torch.optim.Adam([{'params':[p[k]],'lr':lr,'name':k} for k,lr in RATES.items()],eps=1e-8)
@torch.no_grad()
def densify(p,opt,score,seen,limit,frac):
    n=len(score);op=p['opacities'].sigmoid();scale=p['scales'].exp().amax(1)
    max_scale=torch.maximum(torch.full_like(scale,10.),p['means'].norm(dim=-1)*.04)
    keep=(op>.012)&torch.isfinite(p['means']).all(1)&(scale<max_scale)
    if int(keep.sum())<n*.75:keep=op>=torch.quantile(op,.20)
    ids=keep.nonzero().flatten()
    available=max(0,limit-len(ids));count=min(int(n*frac),available)
    ranked=(score/seen.clamp_min(1));ranked[(seen<2)|~keep]=-1
    count=min(count,int((ranked>0).sum()))
    parents=torch.topk(ranked,count).indices if count else ids[:0]
    gather=torch.cat([ids,parents]);new={}
    split=scale[parents]>.03
    # Duplicate high screen-gradient seeds, split broad points along their longest axis.
    old_to_new=torch.full((n,),-1,device=ids.device,dtype=torch.long);old_to_new[ids]=torch.arange(len(ids),device=ids.device)
    pi=old_to_new[parents]
    for k in p:
        a=p[k][gather].clone()
        if count and k=='means':
            axis=torch.nn.functional.one_hot(p['scales'][parents].argmax(1),3).float()
            off=(quat_matrix(p['quats'][parents])@axis[:,:,None])[:,:,0]*scale[parents,None]*torch.where(split[:,None],.45,.12)
            a[pi]-=off;a[len(ids):]+=off
        if count and k=='scales':
            shrink=torch.where(split[:,None],math.log(1.5),0.)
            a[pi]-=shrink;a[len(ids):]-=shrink
        if count and k=='opacities':
            # two equally opaque overlapping splats approximate parent's transmission.
            v=torch.logit((1-torch.sqrt(1-op[parents])).clamp(.005,.995))
            a[pi]=v;a[len(ids):]=v
        new[k]=torch.nn.Parameter(a)
    no=optim(new)
    for k in p:
        old=opt.state.get(p[k],{})
        for key,val in old.items():
            if torch.is_tensor(val) and val.shape==p[k].shape:
                v=val[gather].clone();v[pi]=0;v[len(ids):]=0;no.state[new[k]][key]=v
            else:no.state[new[k]][key]=val
    return new,no,dict(before=n,pruned=n-len(ids),added=count,after=len(gather))
def masked_dssim(im,target,mask):
    # Local SSIM only where the complete window is eligible; do not let masked crowds leak into the objective.
    x=im.permute(2,0,1)[None];y=target.permute(2,0,1)[None];m=mask.float()[None,None]
    def pool(a):return torch.nn.functional.avg_pool2d(a,7,1)
    valid=pool(m)>.999;mx,my=pool(x),pool(y);vx=(pool(x*x)-mx*mx).clamp_min(0);vy=(pool(y*y)-my*my).clamp_min(0);cov=pool(x*y)-mx*my
    ss=((2*mx*my+.01**2)*(2*cov+.03**2))/((mx*mx+my*my+.01**2)*(vx+vy+.03**2))
    return (((1-ss.clamp(-1,1))*.5)*valid).sum()/(valid.sum().clamp_min(1)*3)

def metrics(im,tr,target,mask):
    err=(im-target).abs().mean(-1);sq=(im-target).square().mean(-1);covered=(tr<.5)&mask
    return dict(mae=float(err[mask].mean()),psnr=float(-10*torch.log10(sq[mask].mean().clamp_min(1e-12))),
        coverage=float(covered.sum()/mask.sum()),ssim=float(1-2*masked_dssim(im,target,mask)),covered_mae=float(err[covered].mean()) if covered.any() else None)

def train(a):
    device=a.device;torch.set_num_threads(min(4,THREADS));torch.manual_seed(a.seed);random.seed(a.seed)
    rows,m=data(a.dataset,'train',a.side);out=pathlib.Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if a.resume:p,step=load(a.resume,device)
    else:p,step=init(a.dataset,device,a.seed_count,a.seed),0
    if a.reset_high_sh:
        with torch.no_grad():p['sh'][:,1:].zero_()
    if a.sky_prior:
        sky,_=load(a.sky_prior,device)
        with torch.no_grad():
            keep=p['means'].norm(dim=-1)<2500;use=sky['means'].norm(dim=-1)>=2500
            assert use.any(),'sky prior has no shell points'
            p=params({k:torch.cat([p[k][keep],sky[k][use]],0) for k in p},device)
    opt=optim(p);score=torch.zeros(len(p['means']),device=device);seen=torch.zeros_like(score)
    started=time.monotonic();log=[];order=list(range(len(rows)));random.shuffle(order)
    centers=torch.as_tensor(np.unique([np.array(r[-1]['cameraWorldM'])-np.array(m['worldOriginM']) for r in rows],axis=0),device=device).float()
    def scale_limit():
        with torch.no_grad():
            closest=torch.cdist(p['means'],centers).amin(1)
            allowed=torch.minimum(torch.maximum(torch.full_like(closest,5.),p['means'].norm(dim=-1)*.02),(.14*closest).clamp_min(.008))
            p['scales'].copy_(torch.minimum(p['scales'],allowed.log()[:,None]))
    scale_limit()
    save(p,out/'initial.npz',step,{'degree':a.degree,'origin':m['worldOriginM']})
    for local in range(1,a.steps+1):
        it=step+local;idx=order[(local-1)%len(order)]
        if local%len(rows)==0:random.shuffle(order)
        row=rows[idx];target,mask=get_image(row,a.side,device)
        opt.zero_grad(set_to_none=True);degree=min(a.degree,0 if it<400 else 1 if it<1200 else 2)
        im,tr,(ids,uv)=render(p,row,a.side,device,a.backend,degree)
        # L1 on every eligible pixel; optional masked multiscale structural term.
        loss=((im-target).abs().mean(-1)*mask).sum()/mask.sum().clamp_min(1)
        # Spatially pooled L1 rewards correct structure without mixing masked people into targets.
        mp=mask.float()[None,None]
        def pool(x):return torch.nn.functional.avg_pool2d(x,4,4)
        x=im.permute(2,0,1)[None];y=target.permute(2,0,1)[None]
        sl=((pool(x*mp)-pool(y*mp)).abs().mean(1,keepdim=True)).sum()/pool(mp).sum().clamp_min(1)
        total=loss*.8+masked_dssim(im,target,mask)*.2 if a.loss=='ssim' else loss*.85+sl*.15
        total.backward()
        with torch.no_grad():
            if uv.grad is not None:
                g=uv.grad.reshape(-1,2).norm(dim=-1)*a.side
                score.index_add_(0,ids,g);seen.index_add_(0,ids,torch.ones_like(g))
            # Do not give sky an invented nearby surface or freely varying SH. Keep the actual directional prior fixed.
            frozen=p['means'].norm(dim=-1)>=2500;score[frozen]=0
            frozen_values={k:v[frozen].clone() for k,v in p.items()}
            old_rest=p['sh'][:,1:].clone()
            opt.step()
            p['sh'][:,1:].copy_(old_rest+(p['sh'][:,1:]-old_rest)*.05)
            for k in p:p[k][frozen]=frozen_values[k]
            p['scales'].clamp_(min=math.log(.002))
            max_log=torch.maximum(torch.full_like(p['opacities'],5.),p['means'].norm(dim=-1)*.02).log()
            p['scales'].copy_(torch.minimum(p['scales'],max_log[:,None]))
            if local%5==0:scale_limit()
            p['quats'].copy_(torch.nn.functional.normalize(p['quats'],dim=-1))
            p['opacities'].clamp_(-9,9)
        if local%a.refine_every==0 and local<=a.steps*.8:
            p,opt,d=densify(p,opt,score,seen,a.max_points,a.grow_fraction);score=torch.zeros(len(p['means']),device=device);seen=torch.zeros_like(score)
            print('densify',it,d,flush=True);log.append({'step':it,'densify':d})
        if local==1 or local%20==0:
            entry={'step':it,'points':len(p['means']),'loss':float(loss.detach()),'elapsed_s':time.monotonic()-started}
            log.append(entry);print(json.dumps(entry),flush=True)
        if local%a.save_every==0 or local==a.steps or time.monotonic()-started>a.minutes*60:
            save(p,out/'latest.npz',it,{'degree':a.degree,'origin':m['worldOriginM'],'backend':a.backend,'side':a.side})
            (out/'log.json').write_text(json.dumps(log,indent=2))
        if time.monotonic()-started>a.minutes*60:break
    print('finished',it,len(p['means']),flush=True)

@torch.no_grad()
def evaluate(a):
    torch.set_num_threads(min(4,THREADS));device=a.device;p,step=load(a.model,device);rows,m=data(a.dataset,'holdout',a.side)
    out=pathlib.Path(a.output);out.mkdir(parents=True,exist_ok=True);results=[]
    for row in rows:
        target,mask=get_image(row,a.side,device);im,tr,_=render(p,row,a.side,device,a.backend,a.degree)
        met=metrics(im,tr,target,mask);met.update(name=row[0],photoId=row[-1]['photoId'],heading=row[-1]['heading'],pitch=row[-1]['pitch'])
        results.append(met);print(json.dumps(met),flush=True)
        for label,v in [('render',im),('reference',target),('opacity',(1-tr)[...,None].expand(-1,-1,3))]:
            Image.fromarray((v.cpu().numpy().clip(0,1)*255+.5).astype(np.uint8)).save(out/(row[0][:-4]+'-'+label+'.jpg'),quality=92)
    agg={k:float(np.mean([v[k] for v in results if v[k] is not None])) for k in ['mae','psnr','coverage','covered_mae','ssim']}
    (out/'metrics.json').write_text(json.dumps({'step':step,'side':a.side,'points':len(p['means']),'aggregate':agg,'views':results},indent=2));print(agg)

def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='command',required=True)
    for cmd in ['train','evaluate']:
        p=sub.add_parser(cmd);p.add_argument('dataset');p.add_argument('output');p.add_argument('--side',type=int,default=512)
        p.add_argument('--device',default='cpu');p.add_argument('--backend',choices=['cpu','gsplat'],default='cpu');p.add_argument('--degree',type=int,choices=[0,1,2],default=2)
        if cmd=='train':
            p.add_argument('--loss',choices=['ssim','coarse-l1'],default='ssim');p.add_argument('--steps',type=int,default=1000);p.add_argument('--minutes',type=float,default=15);p.add_argument('--seed',type=int,default=21)
            p.add_argument('--seed-count',type=int,default=252026);p.add_argument('--max-points',type=int,default=450000);p.add_argument('--grow-fraction',type=float,default=.10)
            p.add_argument('--refine-every',type=int,default=100);p.add_argument('--save-every',type=int,default=100);p.add_argument('--resume');p.add_argument('--reset-high-sh',action='store_true');p.add_argument('--sky-prior')
        else:p.add_argument('--model',required=True)
    a=ap.parse_args()
    if a.backend=='cpu' and a.device!='cpu':ap.error('CPU backend requires CPU device')
    (train if a.command=='train' else evaluate)(a)
if __name__=='__main__':main()

"""Differentiable anisotropic Gaussian-splat training in ordinary PyTorch.
No custom CUDA compiler required: project covariance, sort fragments by pixel
and depth, and alpha-composite with a segmented differentiable prefix product.
Train geometry, scales, opacity and first-order view-dependent color using
masked source crops and independent stereo depth. No held-out image access.
This bounded-kernel pilot is not the official 3DGS rasterizer.
"""
import argparse,json,time,math,os
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

class Gaussians(nn.Module):
    def __init__(self,initial,device):
        super().__init__()
        def T(name):return torch.as_tensor(initial[name],dtype=torch.float32,device=device)
        self.register_buffer('base_xyz',T('xyz'));self.register_buffer('axes',T('axes'));self.register_buffer('base_scale',T('scale'))
        self.register_buffer('pos_limit',torch.where(self.base_xyz[:,0:1]>-25,.17,.55))
        self.delta=nn.Parameter(torch.zeros_like(self.base_xyz));self.logscale=nn.Parameter(torch.zeros_like(self.base_scale))
        self.dc=nn.Parameter(torch.logit(T('color').clamp(.02,.98)));self.sh=nn.Parameter(torch.zeros((len(self.dc),3,3),device=device))
        self.opacity=nn.Parameter(torch.full((len(self.dc),),1.0,device=device))
    def values(self):
        return self.base_xyz+self.pos_limit*torch.tanh(self.delta),self.base_scale*torch.exp(self.logscale.clamp(-1.2,1.2)),torch.sigmoid(self.opacity)
    def export(self,path):
        xyz,scale,opacity=self.values()
        np.savez_compressed(path,xyz=xyz.detach().cpu().numpy(),axes=self.axes.cpu().numpy(),scale=scale.detach().cpu().numpy(),opacity=opacity.detach().cpu().numpy(),dc=self.dc.detach().cpu().numpy(),sh=self.sh.detach().cpu().numpy())

def render(model,cam,kernel=4,bg=.43):
    xyz,scale,opacity=model.values();C,M,f,size=cam
    N=size*size;dev=xyz.device
    q=(xyz-C)@M.T;z=q[:,2];uv=q[:,:2]*f/z[:,None].clamp_min(.08)+size/2-.5
    keep=(z>.25)&(uv[:,0]>-kernel-1)&(uv[:,0]<size+kernel)&(uv[:,1]>-kernel-1)&(uv[:,1]<size+kernel)
    ix=keep.nonzero().flatten()
    if ix.numel()==0:
        zero=(model.dc.sum()*0)
        return torch.full((size,size,3),bg,device=dev)+zero,torch.zeros((size,size),device=dev)+zero,torch.zeros((size,size),device=dev)+zero
    q=q[ix];z=z[ix];uv=uv[ix];x,y=q[:,0],q[:,1]
    # Covariance = (projective Jacobian × camera rotation × oriented axes ×
    # scale) times its transpose. A modest pixel variance prevents aliasing.
    A=(M[None]@model.axes[ix])*scale[ix,None,:]
    J=torch.zeros((len(ix),2,3),device=dev)
    J[:,0,0]=f/z;J[:,1,1]=f/z;J[:,0,2]=-f*x/(z*z);J[:,1,2]=-f*y/(z*z)
    B=J@A
    cov=B@B.transpose(1,2)
    # Finite kernel: bound the largest projected standard deviation smoothly.
    a=cov[:,0,0];b=cov[:,0,1];c=cov[:,1,1]
    largest=.5*(a+c+torch.sqrt((a-c)**2+4*b*b+1e-8))
    shrink=torch.clamp((kernel*.62)**2/largest.clamp_min(1e-8),max=1.)
    a=a*shrink+.20;b=b*shrink;c=c*shrink+.20;det=(a*c-b*b).clamp_min(1e-5)
    ai=c/det;bi=-b/det;ci=a/det
    t=torch.arange(-kernel,kernel+1,device=dev);yy,xx=torch.meshgrid(t,t,indexing='ij');offset=torch.stack([xx.flatten(),yy.flatten()],dim=-1)
    pix=uv.detach().round().to(torch.int64)[:,None,:]+offset[None]
    diff=pix.to(uv.dtype)-uv[:,None];dx=diff[...,0];dy=diff[...,1]
    mahal=ai[:,None]*dx*dx+2*bi[:,None]*dx*dy+ci[:,None]*dy*dy
    alpha=opacity[ix,None]*torch.exp(-.5*mahal)
    good=(mahal<10)&(alpha>.0008)&(pix[...,0]>=0)&(pix[...,0]<size)&(pix[...,1]>=0)&(pix[...,1]<size)
    point,fragment=good.nonzero(as_tuple=True)
    if point.numel()==0:
        zero=model.dc.sum()*0
        return torch.full((size,size,3),bg,device=dev)+zero,torch.zeros((size,size),device=dev)+zero,torch.zeros((size,size),device=dev)+zero
    px=pix[point,fragment];pi=px[:,1]*size+px[:,0];az=alpha[point,fragment].clamp(max=.985)
    # Quantized depth only used for sorting, not loss or compositing weights;
    # exact projected floating-point depth retained for supervision.
    depthcode=(z[point].detach()*1000).to(torch.int64).clamp(0,16777215)
    order=torch.argsort(pi*16777216+depthcode)
    ids=pi[order];point=point[order];al=az[order]
    starts=torch.ones_like(ids,dtype=torch.bool);starts[1:]=ids[1:]!=ids[:-1]
    seq=torch.arange(len(ids),device=dev);startIndex=torch.cummax(torch.where(starts,seq,torch.zeros_like(seq)),0).values
    # FP64 segmented prefix avoids long global-prefix cancellation in FP32.
    log=torch.log1p(-al).to(torch.float64);pfx=torch.cumsum(log,0)
    before=pfx[startIndex]-log[startIndex];trans=torch.exp(pfx-log-before).to(torch.float32)
    weight=al*trans
    view=F.normalize(C-xyz[ix],dim=1)
    color=torch.sigmoid(model.dc[ix]+torch.einsum('ncd,nd->nc',model.sh[ix],view))
    rgb=torch.zeros((N,3),device=dev).index_add(0,ids,weight[:,None]*color[point])
    acc=torch.zeros(N,device=dev).index_add(0,ids,weight)
    depth=torch.zeros(N,device=dev).index_add(0,ids,weight*z[point])/acc.clamp_min(.001)
    rgb=rgb+bg*(1-acc[:,None]).clamp(0,1)
    return rgb.reshape(size,size,3),acc.reshape(size,size),depth.reshape(size,size)

def camera(row,device,scale=1.):
    size=int(round(row['size']*scale));f=row['focal']*size/row['size']
    return (torch.tensor(row['C'],dtype=torch.float32,device=device),torch.tensor(row['rotationWorldToCamera'],dtype=torch.float32,device=device),float(f),size)
def load_views(root,meta,dev,resize):
    views=[]
    for row in meta['train']:
        id=row['id'];c=camera(row,dev,resize);size=c[3]
        im=Image.open(root/(id+'-color.png')).convert('RGB').resize((size,size),Image.Resampling.LANCZOS)
        mask=Image.open(root/(id+'-fit.png')).resize((size,size),Image.Resampling.NEAREST);static=Image.open(root/(id+'-static.png')).resize((size,size),Image.Resampling.NEAREST)
        dep=np.load(root/(id+'-depth.npz'));depth=dep['depth'];dm=dep['valid']
        d=np.array(Image.fromarray(depth.astype(np.float32)).resize((size,size),Image.Resampling.NEAREST));m=np.array(Image.fromarray(np.uint8(dm)*255).resize((size,size),Image.Resampling.NEAREST))>0
        views.append((row,c,torch.tensor(np.array(im),device=dev,dtype=torch.float32)/255.,torch.tensor(np.array(mask)>0,device=dev),torch.tensor(np.array(static)>0,device=dev),torch.tensor(d,device=dev),torch.tensor(m,device=dev)))
    return views
def metric(rgb,acc,target,mask,static):
    err=(rgb-target).abs().mean(-1)
    mse=(rgb-target).square().mean(-1)
    return {'fitMAE':float(err[mask].mean()),'fitPSNR':float(-10*torch.log10(mse[mask].mean().clamp_min(1e-9))),'fitCoverage':float((acc[mask]>.35).float().mean()),'staticCoverage':float((acc[static]>.35).float().mean()),'staticMAE':float(err[static].mean())}
def save_img(out,stem,rgb,acc):
    rv=np.uint8(np.clip(rgb.detach().cpu().numpy()*255,0,255));av=np.uint8(np.clip(acc.detach().cpu().numpy()*255,0,255))
    Image.fromarray(rv).save(out/(stem+'.png'));Image.fromarray(av).save(out/(stem+'-alpha.png'))
@torch.no_grad()
def evaluate(model,views,meta,device,out,tag,kernel,resize):
    result=[]
    for row,cam,target,mask,static,depth,dm in views:
        cam=(cam[0].to(device),cam[1].to(device),cam[2],cam[3]);target,mask,static=target.to(device),mask.to(device),static.to(device)
        rgb,acc,d=render(model,cam,kernel)
        result.append({'id':row['id'],**metric(rgb,acc,target,mask,static)})
        if row['id']==views[len(views)//2][0]['id']:save_img(out,'train-'+row['id']+'-'+tag,rgb,acc)
    for row in meta['heldoutCameras']:
        cam=camera(row,device,resize);rgb,acc,_=render(model,cam,kernel);save_img(out,'held-'+row['id']+'-'+tag,rgb,acc)
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('out',type=Path);p.add_argument('--steps',type=int,default=600);p.add_argument('--kernel',type=int,default=4);p.add_argument('--resize',type=float,default=1.);p.add_argument('--max-minutes',type=float,default=12.);p.add_argument('--device',default='cuda');p.add_argument('--checkpoint-every',type=int,default=100);a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True);torch.manual_seed(2026);np.random.seed(2026);torch.set_num_threads(4)
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA not available; no silent fallback')
    dev=torch.device(a.device);meta=json.load(open(a.dataset/'manifest.json'));assert len(meta['train'])==10 and len(meta['heldoutCameras'])==3 and not set(x['id'] for x in meta['train'])&set(x['id'] for x in meta['heldoutCameras'])
    if any((a.dataset/(q['id']+'-color.png')).exists() for q in meta['heldoutCameras']):raise RuntimeError('Holdout image present in training package')
    model=Gaussians(np.load(a.dataset/'initial.npz'),dev);views=load_views(a.dataset,meta,dev,a.resize)
    opt=torch.optim.Adam([{'params':[model.dc],'lr':.024},{'params':[model.sh],'lr':.012},{'params':[model.opacity],'lr':.015},{'params':[model.logscale],'lr':.006},{'params':[model.delta],'lr':.004}],eps=1e-8)
    report={'algorithm':'anisotropic Gaussian projected covariance; bounded raster kernel, segmented front-to-back alpha; train positions, scales, opacity, RGB and first-order directional coefficients','device':torch.cuda.get_device_name(0) if a.device=='cuda' else 'CPU','torch':torch.__version__,'kernel':a.kernel,'resize':a.resize,'gaussians':len(model.dc),'trainingIds':[r['id'] for r in meta['train']],'heldoutIds':[r['id'] for r in meta['heldoutCameras']],'limits':'Frozen provider camera prior, west crops only, masks imperfect, depth partial, no whole-holdout image read. No claim of official rasterizer, competition-level 3DGS or complete geometry.','history':[]}
    print('device',report['device'],'gaussians',report['gaussians'],'resolution',views[0][1][3],flush=True)
    start=time.monotonic();report['initialTraining']=evaluate(model,views,meta,dev,a.out,'initial',a.kernel,a.resize);model.export(a.out/'initial-model.npz')
    print('initial MAE',float(np.mean([r['fitMAE'] for r in report['initialTraining']])),flush=True);rng=np.random.default_rng(2026);losses=[]
    for step in range(1,a.steps+1):
        k=int(rng.integers(0,len(views)));row,cam,target,mask,static,depth,dm=views[k]
        opt.zero_grad(set_to_none=True);rgb,acc,z=render(model,cam,a.kernel)
        # Optimize only predeclared static near/far supported rays. Depth is
        # actual independently cross-checked training stereo, not monocular.
        difference=rgb-target;l1=torch.sqrt(difference.square()+1e-5).mean(-1)[mask].mean()
        coverage=(1-acc[mask]).square().mean()
        depthmask=dm&(acc>.3);valid=depthmask.any();dLoss=(torch.log(z[depthmask].clamp_min(.1)/depth[depthmask].clamp_min(.1))).abs().mean() if bool(valid) else l1*0
        # Mild smoothness prior, no incentive to blur actual source detail.
        l=l1+.07*coverage+.025*dLoss+.004*model.sh.square().mean()+.0015*model.logscale.square().mean()+.0015*model.delta.square().mean()
        if not torch.isfinite(l):raise RuntimeError('Non-finite objective')
        l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        losses.append(float(l.detach()))
        if step%20==0 or step==1:
            info={'step':step,'objective':float(np.mean(losses[-20:])),'viewL1':float(l1.detach()),'coverage':float(acc[mask].mean().detach()),'elapsedSeconds':round(time.monotonic()-start,1)}
            if a.device=='cuda':info['peakAllocatedMiB']=round(torch.cuda.max_memory_allocated()/2**20,1)
            report['history'].append(info);print(json.dumps(info),flush=True)
        if step%a.checkpoint_every==0 or step==a.steps or time.monotonic()-start>a.max_minutes*60:
            model.export(a.out/'optimized-model.npz');report['completedSteps']=step;report['trainingElapsedSeconds']=time.monotonic()-start;(a.out/'training-progress.json').write_text(json.dumps(report,indent=2)+'\n')
            if time.monotonic()-start>a.max_minutes*60:break
    report['finalTraining']=evaluate(model,views,meta,dev,a.out,'optimized',a.kernel,a.resize);model.export(a.out/'optimized-model.npz')
    report['completedSteps']=step;report['totalElapsedSeconds']=time.monotonic()-start
    if a.device=='cuda':report['peakAllocatedMiB']=torch.cuda.max_memory_allocated()/2**20
    (a.out/'training-report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('final training MAE',float(np.mean([r['fitMAE'] for r in report['finalTraining']])),flush=True)
if __name__=='__main__':main()

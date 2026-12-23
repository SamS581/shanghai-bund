"""Residual-driven *training-only* density increase and higher-res adaptation.
Start with a trained Gaussian model, add measured stereo candidates where
training view errors and missing alpha justify them, then optimize. Evaluation
photos are not loaded. Before/after use the same 512-pixel heldout camera poses.
"""
import argparse,json,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from PIL import Image
from train_mapillary_gaussian_pilot import Gaussians,render,load_views,evaluate
def restore(path,dev):
    old=np.load(path);initial={'xyz':old['xyz'],'axes':old['axes'],'scale':old['scale'],'color':1/(1+np.exp(-np.clip(old['dc'],-12,12)))}
    model=Gaussians(initial,dev)
    with torch.no_grad():
        model.dc.copy_(torch.tensor(old['dc'],device=dev));model.sh.copy_(torch.tensor(old['sh'],device=dev));model.opacity.copy_(torch.logit(torch.tensor(old['opacity'],device=dev).clamp(.001,.999)))
    return model,old
@torch.no_grad()
def densify(old,oldfile,initial,views,nadd,dev,kernel):
    xyz=torch.tensor(initial['xyz'],device=dev,dtype=torch.float32);scale=torch.tensor(initial['scale'],device=dev)
    current,_,_=old.values();dist=[]
    for offset in range(0,len(xyz),512):
        d=torch.cdist(xyz[offset:offset+512],current).min(1).values;dist.append(d)
    nearest=torch.cat(dist);novel=nearest>torch.maximum(scale[:,0]*.48,torch.where(xyz[:,0]>-25,.065,.15))
    # Candidate world points are from cross-supported training stereo. Score
    # photometric residual/alpha at their training projections, reject points
    # behind the current opaque foreground or inconsistent with measured depth.
    score=torch.zeros(len(xyz),device=dev);support=torch.zeros_like(score)
    for row,cam,target,mask,static,td,dm in views:
        rgb,acc,dep=render(old,cam,kernel);C,M,f,size=cam
        q=(xyz-C)@M.T;z=q[:,2];uv=(q[:,:2]*f/z[:,None].clamp_min(.1)+size/2-.5).round().long()
        ok=novel&(z>.25)&(uv[:,0]>=1)&(uv[:,0]<size-1)&(uv[:,1]>=1)&(uv[:,1]<size-1)
        ij=ok.nonzero().flatten();u,v=uv[ij,0],uv[ij,1];az=acc[v,u];d=dep[v,u];targetZ=td[v,u]
        vis=static[v,u]&((az<.55)|(z[ij]<d+torch.maximum(torch.full_like(d,.45),.055*d)))
        depthOK=~dm[v,u]|(torch.abs(z[ij]-targetZ)<torch.maximum(torch.full_like(d,.28),.10*targetZ))
        vis&=depthOK
        err=(rgb[v,u]-target[v,u]).abs().mean(-1)+.16*(1-az)
        score[ij]+=torch.where(vis,err,0.);support[ij]+=vis
    score=score/support.clamp_min(1)+.025*torch.minimum(support,torch.tensor(4.,device=dev))
    eligible=novel&(support>=2);score[~eligible]=-1
    n=min(nadd,int(eligible.sum()));assert n>0
    ix=torch.topk(score,n).indices.cpu().numpy()
    init={'xyz':np.concatenate([oldfile['xyz'],initial['xyz'][ix]]),'axes':np.concatenate([oldfile['axes'],initial['axes'][ix]]),'scale':np.concatenate([oldfile['scale'],initial['scale'][ix]]),'color':np.concatenate([1/(1+np.exp(-np.clip(oldfile['dc'],-12,12))),initial['color'][ix]])}
    model=Gaussians(init,dev);N=len(oldfile['xyz'])
    with torch.no_grad():
        model.dc[:N].copy_(torch.tensor(oldfile['dc'],device=dev));model.sh[:N].copy_(torch.tensor(oldfile['sh'],device=dev));model.opacity[:N].copy_(torch.logit(torch.tensor(oldfile['opacity'],device=dev).clamp(.001,.999)));model.opacity[N:].fill_(-.25)
    return model,{'baseGaussians':N,'novelEligibleMeasuredCandidates':int(eligible.sum()),'addedGaussians':n,'newGaussians':N+n,'medianSelectedTrainingSupport':float(torch.median(support[torch.tensor(ix,device=dev)])),'medianResidualPriority':float(torch.median(score[torch.tensor(ix,device=dev)]))}
def main():
    p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('resume',type=Path);p.add_argument('out',type=Path);p.add_argument('--steps',type=int,default=700);p.add_argument('--add',type=int,default=20000);p.add_argument('--kernel',type=int,default=4);p.add_argument('--max-minutes',type=float,default=6);p.add_argument('--device',default='cuda');a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True);torch.manual_seed(2026);torch.set_num_threads(4);rng=np.random.default_rng(2026)
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    dev=torch.device(a.device);meta=json.load(open(a.dataset/'manifest.json'));assert len(meta['train'])==10 and len(meta['heldoutCameras'])==3 and not any((a.dataset/(q['id']+'-color.png')).exists() for q in meta['heldoutCameras'])
    views=load_views(a.dataset,meta,dev,1.);old,oldfile=restore(a.resume,dev);start=time.monotonic()
    initialTraining=evaluate(old,views,meta,dev,a.out,'initial',a.kernel,1.);old.export(a.out/'initial-model.npz')
    model,ds=densify(old,oldfile,np.load(a.dataset/'initial.npz'),views,a.add,dev,a.kernel)
    print('density increase',json.dumps(ds),flush=True);del old
    report={'algorithm':'residual-driven addition of training-only cross-supported measured seeds plus anisotropic view-dependent optimization','device':torch.cuda.get_device_name(0) if a.device=='cuda' else 'CPU','torch':torch.__version__,'kernel':a.kernel,'resize':1.,'gaussians':len(model.dc),'densification':ds,'trainingIds':[r['id'] for r in meta['train']],'heldoutIds':[r['id'] for r in meta['heldoutCameras']],'initialTraining':initialTraining,'history':[],'skySilhouettePenalty':.045,'limits':'The before model is the preceding optimized 384px model rendered at the new resolution. Only training residual and stereo candidates choose density; heldout images excluded. Not full official 3DGS density control.'}
    skyMasks={r['id']:torch.tensor(np.array(Image.open(a.dataset/(r['id']+'-sky.png')))>0,device=dev) for r in meta['train']}
    opt=torch.optim.Adam([{'params':[model.dc],'lr':.013},{'params':[model.sh],'lr':.007},{'params':[model.opacity],'lr':.010},{'params':[model.logscale],'lr':.004},{'params':[model.delta],'lr':.0025}])
    losses=[]
    for step in range(1,a.steps+1):
        row,cam,target,mask,static,depth,dm=views[int(rng.integers(len(views)))]
        opt.zero_grad(set_to_none=True);rgb,acc,z=render(model,cam,a.kernel)
        l1=torch.sqrt((rgb-target).square()+1e-5).mean(-1)[mask].mean();coverage=(1-acc[mask]).square().mean();depthmask=dm&(acc>.3)
        dLoss=(torch.log(z[depthmask].clamp_min(.1)/depth[depthmask].clamp_min(.1))).abs().mean() if bool(depthmask.any()) else l1*0
        sky=skyMasks[row['id']];silhouette=acc[sky].mean() if bool(sky.any()) else l1*0
        l=l1+.06*coverage+.025*dLoss+.045*silhouette+.003*model.sh.square().mean()+.0015*model.logscale.square().mean()+.0015*model.delta.square().mean()
        if not torch.isfinite(l):raise RuntimeError('Non-finite loss')
        l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();losses.append(float(l.detach()))
        if step%20==0 or step==1:
            info={'step':step,'objective':float(np.mean(losses[-20:])),'viewL1':float(l1.detach()),'coverage':float(acc[mask].mean().detach()),'elapsedSeconds':round(time.monotonic()-start,1)}
            if a.device=='cuda':info['peakAllocatedMiB']=round(torch.cuda.max_memory_allocated()/2**20,1)
            report['history'].append(info);print(json.dumps(info),flush=True)
        if step%100==0 or step==a.steps or time.monotonic()-start>a.max_minutes*60:
            model.export(a.out/'optimized-model.npz');report['completedSteps']=step;(a.out/'training-progress.json').write_text(json.dumps(report,indent=2)+'\n')
            if time.monotonic()-start>a.max_minutes*60:break
    report['completedSteps']=step;report['finalTraining']=evaluate(model,views,meta,dev,a.out,'optimized',a.kernel,1.);model.export(a.out/'optimized-model.npz');report['totalElapsedSeconds']=time.monotonic()-start
    if a.device=='cuda':report['peakAllocatedMiB']=torch.cuda.max_memory_allocated()/2**20
    (a.out/'training-report.json').write_text(json.dumps(report,indent=2)+'\n');print('final MAE',np.mean([r['fitMAE'] for r in report['finalTraining']]),flush=True)
if __name__=='__main__':main()

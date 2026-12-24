"""Joint four-heading adaptation of the existing western Gaussian model.
One 3D parameter cloud serves every heading; source-photo-level split.
No heldout pixels, no independent per-heading cross-fades.
"""
import argparse,json,time
from pathlib import Path
import numpy as np,torch
from PIL import Image
from train_mapillary_gaussian_pilot import Gaussians,render,load_views,evaluate
from refine_mapillary_gaussian_pilot import restore

def main():
    p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('resume',type=Path);p.add_argument('out',type=Path);p.add_argument('--steps',type=int,default=1600);p.add_argument('--kernel',type=int,default=4);p.add_argument('--max-minutes',type=float,default=8);p.add_argument('--device',default='cuda');p.add_argument('--resize',type=float,default=1.);p.add_argument('--train-count',type=int,default=10);p.add_argument('--holdout-count',type=int,default=3);p.add_argument('--cpu-views',action='store_true');p.add_argument('--sky-weight',type=float,default=.055);a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True);torch.manual_seed(2026);torch.set_num_threads(4);rng=np.random.default_rng(2026)
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    dev=torch.device(a.device);meta=json.load(open(a.dataset/'manifest.json'))
    trainids={q['photoId'] for q in meta['train']};heldids={q['photoId'] for q in meta['heldoutCameras']}
    assert len(trainids)==a.train_count and len(heldids)==a.holdout_count and not trainids&heldids and len(meta['train'])==4*a.train_count and len(meta['heldoutCameras'])==4*a.holdout_count
    assert not any((a.dataset/(q['id']+'-color.png')).exists() for q in meta['heldoutCameras'])
    old,oldfile=restore(a.resume,dev);seeds=np.load(a.dataset/'additional.npz');N=len(oldfile['xyz'])
    xyz=np.concatenate([oldfile['xyz'],seeds['xyz']]);model=Gaussians({'xyz':xyz,'axes':np.concatenate([oldfile['axes'],seeds['axes']]),'scale':np.concatenate([oldfile['scale'],seeds['scale']]),'color':np.concatenate([1/(1+np.exp(-np.clip(oldfile['dc'],-12,12))),seeds['color']])},dev)
    with torch.no_grad():
        model.dc[:N].copy_(torch.tensor(oldfile['dc'],device=dev));model.sh[:N].copy_(torch.tensor(oldfile['sh'],device=dev));model.opacity[:N].copy_(torch.logit(torch.tensor(oldfile['opacity'],device=dev).clamp(.001,.999)));model.opacity[N:].fill_(-.15)
        # Larger position tolerance at the far end, still bounded by measured
        # initial geometry scales. Near points may not drift into the walk lane.
        local=torch.tensor(np.concatenate([oldfile['scale'],seeds['scale']])[:,0:1],device=dev)
        model.pos_limit.copy_(torch.clamp(local*1.4,.075,3.5));model.pos_limit[:N].clamp_(max=.35)
    views=load_views(a.dataset,meta,torch.device('cpu') if a.cpu_views else dev,a.resize);start=time.monotonic()
    # First comparison is seed-augmented unoptimized 360 model; separately
    # render prior west-only for heldout baseline, with identical poses.
    prior=evaluate(old,views,meta,dev,a.out,'prior',a.kernel,a.resize)
    del old
    initial=evaluate(model,views,meta,dev,a.out,'initial',a.kernel,a.resize);model.export(a.out/'initial-model.npz')
    report={'algorithm':'shared warm-start anisotropic radiance model in four directions','device':torch.cuda.get_device_name(0) if a.device=='cuda' else 'CPU','torch':torch.__version__,'kernel':a.kernel,'resize':a.resize,'gaussians':len(model.dc),'previousTrainedGaussians':N,'additionalMeasuredSeeds':len(xyz)-N,'cpuViews':a.cpu_views,'skyWeight':a.sky_weight,'trainingPhotoIds':sorted(trainids),'heldoutPhotoIds':sorted(heldids),'priorTraining':prior,'initialTraining':initial,'history':[],'limits':'Four sectors share geometry; whole original panorama holdout. No sky/ground/water or transient crowd training. East skyline is sparse. Prior west optimized weights retained at initialization.'}
    masks={r['id']:torch.tensor(np.array(Image.open(a.dataset/(r['id']+'-sky.png')).resize((int(round(r['size']*a.resize)),)*2,Image.Resampling.NEAREST))>0,device=torch.device("cpu") if a.cpu_views else dev) for r in meta["train"]}
    opt=torch.optim.Adam([{'params':[model.dc],'lr':.014},{'params':[model.sh],'lr':.007},{'params':[model.opacity],'lr':.013},{'params':[model.logscale],'lr':.004},{'params':[model.delta],'lr':.003}])
    # Round-robin heading stratification, random source within headings.
    sectors=['west','north','east','south'];group={s:[v for v in views if v[0]['sector']==s] for s in sectors};losses=[];sectorLoss={s:[] for s in sectors}
    for step in range(1,a.steps+1):
        sector=sectors[(step-1)%4];g=group[sector];row,cam,target,mask,static,depth,dm=g[int(rng.integers(len(g)))]
        cam=(cam[0].to(dev),cam[1].to(dev),cam[2],cam[3]);target,mask,static,depth,dm=[q.to(dev) for q in (target,mask,static,depth,dm)]
        opt.zero_grad(set_to_none=True);rgb,acc,z=render(model,cam,a.kernel)
        l1=torch.sqrt((rgb-target).square()+1e-5).mean(-1)[mask].mean();coverage=(1-acc[mask]).square().mean();depthmask=dm&(acc>.3)
        dLoss=(torch.log(z[depthmask].clamp_min(.1)/depth[depthmask].clamp_min(.1))).abs().mean() if bool(depthmask.any()) else l1*0
        sky=masks[row['id']].to(dev);silhouette=acc[sky].mean() if bool(sky.any()) else l1*0
        # A mild prior on the already optimized west subset guards against
        # catastrophic drift once broader view supervision is introduced.
        anchor=.002*model.delta[:N].square().mean()
        l=l1+.06*coverage+.025*dLoss+a.sky_weight*silhouette+.003*model.sh.square().mean()+.0015*model.logscale.square().mean()+anchor
        if not torch.isfinite(l):raise RuntimeError('Non-finite loss')
        l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();losses.append(float(l.detach()));sectorLoss[sector].append(float(l1.detach()))
        if step%40==0 or step==1:
            info={'step':step,'objective':float(np.mean(losses[-40:])),'sectorRecentL1':{s:float(np.mean(a[-10:])) if a else None for s,a in sectorLoss.items()},'elapsedSeconds':round(time.monotonic()-start,1)}
            if a.device=='cuda':info['peakAllocatedMiB']=round(torch.cuda.max_memory_allocated()/2**20,1)
            report['history'].append(info);print(json.dumps(info),flush=True)
        if step%200==0 or step==a.steps or time.monotonic()-start>a.max_minutes*60:
            model.export(a.out/'optimized-model.npz');report['completedSteps']=step;(a.out/'training-progress.json').write_text(json.dumps(report,indent=2)+'\n')
            if time.monotonic()-start>a.max_minutes*60:break
    report['completedSteps']=step;report['finalTraining']=evaluate(model,views,meta,dev,a.out,'optimized',a.kernel,a.resize);model.export(a.out/'optimized-model.npz');report['totalElapsedSeconds']=time.monotonic()-start
    if a.device=='cuda':report['peakAllocatedMiB']=torch.cuda.max_memory_allocated()/2**20
    (a.out/'training-report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('final MAE',np.mean([r['fitMAE'] for r in report['finalTraining']]),flush=True)
if __name__=='__main__':main()

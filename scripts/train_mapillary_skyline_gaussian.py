"""Fit actual far-city radiance from long-baseline stereo seeds. Whole-photo
evaluation only at predetermined cameras, without loading their colors."""
import argparse,json,time
from pathlib import Path
import numpy as np,torch
from PIL import Image
from train_mapillary_gaussian_pilot import Gaussians,render,load_views,evaluate
from refine_mapillary_gaussian_pilot import restore
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('out',type=Path);p.add_argument('--steps',type=int,default=1300);p.add_argument('--max-minutes',type=float,default=5);p.add_argument('--device',default='cuda');p.add_argument('--kernel',type=int,default=4);p.add_argument('--train-count',type=int,default=23);p.add_argument('--holdout-count',type=int,default=6);p.add_argument('--resume',type=Path);p.add_argument('--cpu-views',action='store_true');a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);torch.manual_seed(2026);torch.set_num_threads(4);rng=np.random.default_rng(2026)
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 dev=torch.device(a.device);meta=json.load(open(a.dataset/'manifest.json'));assert len(meta['train'])==a.train_count and len(meta['heldoutCameras'])==a.holdout_count
 assert not set(q['id'] for q in meta['train'])&set(q['id'] for q in meta['heldoutCameras']) and not any((a.dataset/(q['id']+'-color.png')).exists() for q in meta['heldoutCameras'])
 seeds=np.load(a.dataset/'initial.npz');old=None
 if a.resume:
    old,oldfile=restore(a.resume,dev);N=len(oldfile['xyz'])
    model=Gaussians({'xyz':np.concatenate([oldfile['xyz'],seeds['xyz']]),'axes':np.concatenate([oldfile['axes'],seeds['axes']]),'scale':np.concatenate([oldfile['scale'],seeds['scale']]),'color':np.concatenate([1/(1+np.exp(-np.clip(oldfile['dc'],-12,12))),seeds['color']])},dev)
    with torch.no_grad():
        model.dc[:N].copy_(torch.tensor(oldfile['dc'],device=dev));model.sh[:N].copy_(torch.tensor(oldfile['sh'],device=dev));model.opacity[:N].copy_(torch.logit(torch.tensor(oldfile['opacity'],device=dev).clamp(.001,.999)))
 else:model=Gaussians(seeds,dev)
 with torch.no_grad():model.pos_limit.copy_(torch.clamp(model.base_scale[:,0:1]*1.7,.65,5.4))
 views=load_views(a.dataset,meta,torch.device('cpu') if a.cpu_views else dev,1.);sky={q['id']:torch.tensor(np.array(Image.open(a.dataset/(q['id']+'-sky.png')))>0,device=torch.device('cpu') if a.cpu_views else dev) for q in meta['train']}
 opt=torch.optim.Adam([{'params':[model.dc],'lr':.025},{'params':[model.sh],'lr':.012},{'params':[model.opacity],'lr':.017},{'params':[model.logscale],'lr':.006},{'params':[model.delta],'lr':.003}])
 start=time.monotonic();prior=evaluate(old,views,meta,dev,a.out,'prior',a.kernel,1.) if old is not None else None;del old;initial=evaluate(model,views,meta,dev,a.out,'initial',a.kernel,1.);model.export(a.out/'initial-model.npz')
 report={'algorithm':'anisotropic far skyline radiance optimization from long-baseline measured points','device':torch.cuda.get_device_name(0) if a.device=='cuda' else 'CPU','torch':torch.__version__,'kernel':a.kernel,'resize':1.,'gaussians':len(model.dc),'trainingIds':[q['id'] for q in meta['train']],'heldoutIds':[q['id'] for q in meta['heldoutCameras']],'initialTraining':initial,'priorTraining':prior,'warmStarted':bool(a.resume),'history':[],'limits':'Actual long-baseline static depth seeds; separate heldout entire panorama. No sky, river or near people. All-static incomplete pixels retained in independent scores.'}
 losses=[]
 for step in range(1,a.steps+1):
    row,cam,target,mask,static,depth,dm=views[int(rng.integers(len(views)))];cam=(cam[0].to(dev),cam[1].to(dev),cam[2],cam[3]);target,mask,static,depth,dm=[q.to(dev) for q in (target,mask,static,depth,dm)];opt.zero_grad(set_to_none=True);rgb,acc,z=render(model,cam,a.kernel)
    l1=torch.sqrt((rgb-target).square()+1e-5).mean(-1)[mask].mean();coverage=(1-acc[mask]).square().mean();dmask=dm&(acc>.3)
    depthloss=torch.log(z[dmask].clamp_min(.1)/depth[dmask].clamp_min(.1)).abs().mean() if bool(dmask.any()) else 0*l1
    sk=sky[row['id']].to(dev);sil=acc[sk].mean() if bool(sk.any()) else 0*l1
    loss=l1+.065*coverage+.025*depthloss+.06*sil+.003*model.sh.square().mean()+.0015*model.delta.square().mean()+.0015*model.logscale.square().mean()
    if not torch.isfinite(loss):raise RuntimeError('Non-finite objective')
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();losses.append(float(loss.detach()))
    if step==1 or step%40==0:
        r={'step':step,'objective':float(np.mean(losses[-40:])),'fitMAE':float(l1.detach()),'elapsedSeconds':round(time.monotonic()-start,1)}
        if a.device=='cuda':r['peakAllocatedMiB']=round(torch.cuda.max_memory_allocated()/2**20,1)
        report['history'].append(r);print(json.dumps(r),flush=True)
    if step%200==0 or step==a.steps or time.monotonic()-start>a.max_minutes*60:
        model.export(a.out/'optimized-model.npz');report['completedSteps']=step;(a.out/'training-progress.json').write_text(json.dumps(report,indent=2)+'\n')
        if time.monotonic()-start>a.max_minutes*60:break
 report['completedSteps']=step;report['finalTraining']=evaluate(model,views,meta,dev,a.out,'optimized',a.kernel,1.);model.export(a.out/'optimized-model.npz');report['totalElapsedSeconds']=time.monotonic()-start
 if a.device=='cuda':report['peakAllocatedMiB']=torch.cuda.max_memory_allocated()/2**20
 (a.out/'training-report.json').write_text(json.dumps(report,indent=2)+'\n');print('final MAE',np.mean([r['fitMAE'] for r in report['finalTraining']]),flush=True)
if __name__=='__main__':main()

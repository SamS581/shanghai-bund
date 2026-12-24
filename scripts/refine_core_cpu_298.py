"""CPU-only warm refinement of an already selected local tile.
Never move measured centers, alter other tiles, or use heldout colors.
Optimize local anisotropic scales, opacity and DC color within explicit trust region.
"""
import argparse,time,json
from pathlib import Path
import numpy as np,torch
import train_photoreal_adaptive as b
p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('baseline');p.add_argument('out',type=Path);p.add_argument('--core-count',type=int,required=True);p.add_argument('--side',type=int,default=640);p.add_argument('--minutes',type=float,default=8);a=p.parse_args();a.out.mkdir(exist_ok=True);torch.set_num_threads(3)
f=np.load(a.baseline);n=len(f['means']);k=n-a.core_count;assert k>0
fixed={q:torch.from_numpy(f[q]).float() for q in ['means','scales','quats','opacities','sh']};init={q:fixed[q][k:].clone() for q in fixed}
scale=torch.nn.Parameter(init['scales'].clone());opacity=torch.nn.Parameter(init['opacities'].clone());dc=torch.nn.Parameter(init['sh'][:,:1].clone())
opt=torch.optim.Adam([{'params':[scale],'lr':.0015},{'params':[opacity],'lr':.012},{'params':[dc],'lr':.004}]);rows,m=b.data(a.dataset,'train',a.side)
rng=np.random.default_rng(498);start=time.monotonic();rec=[]
def model():
 return dict(means=fixed['means'],quats=fixed['quats'],scales=torch.cat([fixed['scales'][:k],scale]),opacities=torch.cat([fixed['opacities'][:k],opacity]),sh=torch.cat([fixed['sh'][:k],torch.cat([dc,init['sh'][:,1:]],dim=1)]))
def save(i):
 data={q:v.detach().cpu().numpy() for q,v in model().items()};np.savez_compressed(a.out/'latest.npz',**data,step=np.array(i));(a.out/'log.json').write_text(json.dumps(rec,indent=2))
for epoch in range(5):
 for j in rng.permutation(len(rows)):
  i=len(rec)+1;row=rows[j];opt.zero_grad(set_to_none=True);im,tr,_=b.render(model(),row,a.side,'cpu','cpu',2);target,mask=b.get_image(row,a.side,'cpu')
  loss=((im-target).abs().mean(-1)*mask).sum()/mask.sum().clamp_min(1);ss=b.masked_dssim(im,target,mask);prior=(scale-init['scales']).square().mean()*.04+(opacity-init['opacities']).square().mean()*.002+(dc-init['sh'][:,:1]).square().mean()*.04
  total=loss*.8+ss*.2+prior;total.backward();opt.step()
  with torch.no_grad():
   scale.copy_(torch.maximum(torch.minimum(scale,init['scales']+.14),init['scales']-.22));opacity.copy_(torch.maximum(torch.minimum(opacity,init['opacities']+.8),init['opacities']-.8));dc.copy_(torch.maximum(torch.minimum(dc,init['sh'][:,:1]+.20),init['sh'][:,:1]-.20))
  rec.append({'step':i,'photo':row[0],'mae':float(loss.detach()),'dssim':float(ss.detach()),'elapsedS':time.monotonic()-start})
  if i==1 or i%10==0: print(rec[-1],flush=True)
  if i%20==0:save(i)
  if time.monotonic()-start>a.minutes*60:save(i);print('bounded stop',i,flush=True);raise SystemExit
save(len(rec))

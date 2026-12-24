"""Independent paired native CPU evaluation of exact prior and refined raw field.
Frozen eligibility and prior-supported region. No retraining on holdouts."""
import argparse,json
from pathlib import Path
import numpy as np,torch
from PIL import Image
import train_photoreal_adaptive as b
p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('baseline');p.add_argument('candidate');p.add_argument('out',type=Path);p.add_argument('--side',type=int,default=512);a=p.parse_args();a.out.mkdir(exist_ok=True);torch.set_num_threads(3)
rows,m=b.data(a.dataset,'holdout',a.side);base,_=b.load(a.baseline,'cpu');cand,step=b.load(a.candidate,'cpu');assert np.array_equal(base['means'].detach().numpy(),cand['means'].detach().numpy());assert np.array_equal(base['quats'].detach().numpy(),cand['quats'].detach().numpy());out=[]
for row in rows:
 target,mask=b.get_image(row,a.side,'cpu')
 with torch.no_grad():
  r0,t0,_=b.render(base,row,a.side,'cpu','cpu',2);r1,t1,_=b.render(cand,row,a.side,'cpu','cpu',2)
 fixed=mask&(t0<.4);mae=lambda v,s:float((v-target).abs()[s].mean()) if s.any() else None
 rec={'name':row[0],'id':row[-1]['photoId'],'eligible':int(mask.sum()),'fixed':int(fixed.sum()),'baselineMAE':mae(r0,mask),'candidateMAE':mae(r1,mask),'baselineFixed':mae(r0,fixed),'candidateFixed':mae(r1,fixed),'baselineCoverage':float((t0[mask]<.5).float().mean()),'candidateCoverage':float((t1[mask]<.5).float().mean())}
 out.append(rec);print(rec,flush=True)
 if row[-1]['heading'] in (240,300) and row[-1]['pitch']==0:
  for name,img in [('reference',target),('baseline',r0),('candidate',r1)]:Image.fromarray(np.uint8(np.clip(img.numpy(),0,1)*255+.5)).save(a.out/(row[0][:-4]+'-'+name+'.jpg'),quality=92)
agg={k:float(np.mean([v[k] for v in out if v[k] is not None])) for k in rec if k not in ('name','id')};(a.out/'report.json').write_text(json.dumps({'step':int(step),'side':a.side,'aggregate':agg,'views':out,'limits':'Raw local field only. Exact centers and quaternions preserved; independent masked whole-photo holdouts. Integrated visual QA required before use.'},indent=2));print(agg)
